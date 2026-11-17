// ファイル名: app/src/main/java/com/github/tkirino/gobanviewer/MainActivity.kt
package com.github.tkirino.gobanviewer

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.github.tkirino.gobanreader.vision.YoloCornerDetector
import com.github.tkirino.gobanviewer.camera.CameraManager
import com.github.tkirino.gobanviewer.network.HttpServerManager
import com.github.tkirino.gobanviewer.network.NetworkClient
import com.github.tkirino.gobanviewer.ui.theme.GobanViewerTheme
import com.github.tkirino.gobanviewer.utils.ImageUtils
import org.opencv.core.Mat
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.channels.FileChannel
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {

    private lateinit var cameraExecutor: ExecutorService
    private var previewViewInstance: PreviewView? = null
    private lateinit var cameraManager: CameraManager
    private var httpServerManager: HttpServerManager? = null

    private var yoloCornerDetector: YoloCornerDetector? = null
    private var cornerInterpreter: Interpreter? = null
    private val pipelineManager = BoardPipelineManager()

    private var detectedCornersState = mutableStateOf<List<org.opencv.core.Point>?>(null)
    private var squareSizeState = mutableStateOf(1000f)

    // スナップショット配信用に、直近の矩形化済みMatおよびコーナーを保持[cite: 17]
    private var latestRectifiedMat: Mat? = null
    private var latestCorners: List<org.opencv.core.Point>? = null
    private val frameLock = Any()

    // ★ プレビュー配信用の軽量生フレーム（JPEG）を保持する変数とロック
    private var latestPreviewBytes: ByteArray? = null
    private val previewLock = Any()

    private val networkClient = NetworkClient { _, message ->
        Log.d("MainActivity", message)
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
    }

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (!isGranted) {
            Toast.makeText(this, "Camera permission is required.", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        if (!org.opencv.android.OpenCVLoader.initDebug()) {
            Log.e("MainActivity", "OpenCVの初期化に失敗しました。")
        }

        cameraExecutor = Executors.newSingleThreadExecutor()
        initYoloDetector()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        // HTTPサーバー初期化：プレビュー（生カメラ映像）およびスナップショット（1000x1000）に対応
        httpServerManager = HttpServerManager(
            port = 8080,
            onGetPreview = {
                // ★ プレビュー用には、カメラの生フレームから作成した軽量JPEGを返す
                var bytes: ByteArray? = null
                synchronized(previewLock) {
                    bytes = latestPreviewBytes
                }
                bytes
            },
            onGetSnapshot = {
                var pngBytes: ByteArray? = null
                synchronized(frameLock) {
                    val rectified = latestRectifiedMat
                    if (rectified != null && !rectified.empty()) {
                        try {
                            val mobd = org.opencv.core.MatOfByte()

                            // ★ RGBA（Bitmap由来）を OpenCV が期待する BGRA に正しく変換して青みを解消
                            val encodeMat = org.opencv.core.Mat()
                            if (rectified.channels() == 4) {
                                org.opencv.imgproc.Imgproc.cvtColor(rectified, encodeMat, org.opencv.imgproc.Imgproc.COLOR_RGBA2BGRA)
                            } else if (rectified.channels() == 3) {
                                org.opencv.imgproc.Imgproc.cvtColor(rectified, encodeMat, org.opencv.imgproc.Imgproc.COLOR_RGB2BGR)
                            } else {
                                rectified.copyTo(encodeMat)
                            }

                            org.opencv.imgcodecs.Imgcodecs.imencode(".png", encodeMat, mobd)
                            pngBytes = mobd.toArray()
                            mobd.release()
                            encodeMat.release()
                        } catch (e: Exception) {
                            Log.e("MainActivity", "スナップショットエンコードエラー", e)
                        }
                    }
                }
                pngBytes
            },
            onCommandReceived = { command ->
                Log.d("MainActivity", "PCからのコマンド受信: $command")
            }
        ).also { it.start() }

        setContent {
            GobanViewerTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    MainScreen(
                        onReadyClicked = { networkClient.sendReadySignal() },
                        corners = detectedCornersState.value,
                        squareSize = squareSizeState.value
                    )
                }
            }
        }
    }

    private fun initYoloDetector() {
        try {
            val assetFileDescriptor = assets.openFd("board_corner_model.tflite")
            val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
            val fileChannel = inputStream.channel
            val mappedByteBuffer = fileChannel.map(
                FileChannel.MapMode.READ_ONLY,
                assetFileDescriptor.startOffset,
                assetFileDescriptor.declaredLength
            )
            cornerInterpreter = Interpreter(mappedByteBuffer)
            cornerInterpreter?.let {
                yoloCornerDetector = YoloCornerDetector(it)
            }
        } catch (e: Exception) {
            Log.e("MainActivity", "YoloCornerDetector初期化失敗", e)
        }
    }

    private fun initCamera(viewFinder: PreviewView) {
        cameraManager = CameraManager(this, this, viewFinder, cameraExecutor)

        cameraManager.startCamera(
            onFrameAnalyzed = { imageProxy ->
                try {
                    val bitmap = ImageUtils.imageProxyToBitmap(imageProxy)
                    if (bitmap != null) {
                        // ------------------------------------------------------------------
                        // ★ ルートA：プレビュー配信用に生フレームを軽量なJPEGに分岐・圧縮
                        // ------------------------------------------------------------------
                        try {
                            // 人間の目視確認用として適度なサイズに縮小（例: 幅480px等に調整）
                            val scaledBitmap = android.graphics.Bitmap.createScaledBitmap(bitmap, 480, 640, true)
                            val stream = java.io.ByteArrayOutputStream()
                            scaledBitmap.compress(android.graphics.Bitmap.CompressFormat.JPEG, 50, stream) // 品質50で軽量化
                            val jpegBytes = stream.toByteArray()
                            scaledBitmap.recycle()

                            synchronized(previewLock) {
                                latestPreviewBytes = jpegBytes
                            }
                        } catch (e: Exception) {
                            Log.e("MainActivity", "プレビュー用JPEG生成エラー", e)
                        }

                        // ------------------------------------------------------------------
                        // ★ ルートB：従来通りのYOLO・透視変換パイプライン（1000x1000解析用）[cite: 17]
                        // ------------------------------------------------------------------
                        if (yoloCornerDetector != null) {
                            val width = bitmap.width
                            val height = bitmap.height
                            val squareSize = minOf(width, height).toFloat()
                            squareSizeState.value = squareSize

                            val mat = org.opencv.core.Mat()
                            org.opencv.android.Utils.bitmapToMat(bitmap, mat)

                            val (rectifiedMat, corners) = pipelineManager.processFrameAndGetRectified(mat, yoloCornerDetector!!)

                            synchronized(frameLock) {
                                latestRectifiedMat?.release()
                                latestRectifiedMat = rectifiedMat
                                latestCorners = corners
                            }

                            runOnUiThread {
                                detectedCornersState.value = corners
                            }

                            mat.release()
                        }
                        bitmap.recycle()
                    }
                } catch (e: Exception) {
                    Log.e("MainActivity", "フレーム解析エラー: ${e.message}")
                } finally {
                    imageProxy.close()
                }
            },
            onError = { errorMsg ->
                Log.e("MainActivity", errorMsg)
                Toast.makeText(this, errorMsg, Toast.LENGTH_SHORT).show()
            }
        )
    }

    @Composable
    fun MainScreen(
        onReadyClicked: () -> Unit,
        corners: List<org.opencv.core.Point>?,
        squareSize: Float
    ) {
        val configuration = LocalConfiguration.current
        val screenWidthDp = configuration.screenWidthDp.dp

        var viewWidth by remember { mutableStateOf(0f) }
        var viewHeight by remember { mutableStateOf(0f) }

        val scale = if (viewWidth > 0f && squareSize > 0f) viewWidth / squareSize else 1f

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black),
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .size(screenWidthDp, screenWidthDp)
                    .align(Alignment.Center)
                    .background(Color.DarkGray)
                    .clipToBounds()
                    .onSizeChanged { size ->
                        viewWidth = size.width.toFloat()
                        viewHeight = size.height.toFloat()
                    },
                contentAlignment = Alignment.Center
            ) {
                AndroidView(
                    modifier = Modifier.fillMaxSize(),
                    factory = { ctx ->
                        PreviewView(ctx).apply {
                            scaleType = PreviewView.ScaleType.FILL_CENTER
                            previewViewInstance = this
                            initCamera(this)
                        }
                    }
                )

                Canvas(modifier = Modifier.fillMaxSize()) {
                    if (scale == 0f) return@Canvas

                    fun toOffset(p: org.opencv.core.Point) = Offset(
                        p.x.toFloat() * scale,
                        p.y.toFloat() * scale
                    )

                    if (corners != null && corners.size == 4) {
                        for (i in corners.indices) {
                            drawLine(
                                color = Color.Green,
                                strokeWidth = 6f,
                                start = toOffset(corners[i]),
                                end = toOffset(corners[(i + 1) % corners.size])
                            )
                        }
                    }
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(bottom = 32.dp),
                contentAlignment = Alignment.BottomCenter
            ) {
                Button(onClick = { onReadyClicked() }) {
                    Text(text = "READY (準備完了)")
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        httpServerManager?.stop()
        cornerInterpreter?.close()
        cameraExecutor.shutdown()
        synchronized(frameLock) {
            latestRectifiedMat?.release()
        }
    }
}
