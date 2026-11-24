// ファイル名: app/src/main/java/com/github/tkirino/gobanviewer/MainActivity.kt
package com.github.tkirino.gobanviewer

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ColorMatrix
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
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

    private var latestRectifiedMat: Mat? = null
    private var latestCorners: List<org.opencv.core.Point>? = null
    private val frameLock = Any()

    private var latestPreviewBytes: ByteArray? = null
    private val previewLock = Any()

    private val PREF_NAME = "GobanViewerPrefs"
    private val KEY_PC_IP = "saved_pc_ip"

    private lateinit var networkClient: NetworkClient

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

        if (ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        networkClient = NetworkClient { success, message ->
            Log.d("MainActivity", message)
            Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
        }

        httpServerManager = HttpServerManager(
            port = 8080,
            onGetPreview = {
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
                            val encodeMat = org.opencv.core.Mat()
                            if (rectified.channels() == 4) {
                                org.opencv.imgproc.Imgproc.cvtColor(
                                    rectified,
                                    encodeMat,
                                    org.opencv.imgproc.Imgproc.COLOR_RGBA2BGRA
                                )
                            } else if (rectified.channels() == 3) {
                                org.opencv.imgproc.Imgproc.cvtColor(
                                    rectified,
                                    encodeMat,
                                    org.opencv.imgproc.Imgproc.COLOR_RGB2BGR
                                )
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
                    MainScreen()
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
                        try {
                            val scaledBitmap =
                                android.graphics.Bitmap.createScaledBitmap(bitmap, 480, 640, true)
                            val stream = java.io.ByteArrayOutputStream()
                            scaledBitmap.compress(
                                android.graphics.Bitmap.CompressFormat.JPEG,
                                50,
                                stream
                            )
                            val jpegBytes = stream.toByteArray()
                            scaledBitmap.recycle()

                            synchronized(previewLock) {
                                latestPreviewBytes = jpegBytes
                            }
                        } catch (e: Exception) {
                            Log.e("MainActivity", "プレビュー用JPEG生成エラー", e)
                        }

                        if (yoloCornerDetector != null) {
                            val width = bitmap.width
                            val height = bitmap.height
                            val squareSize = minOf(width, height).toFloat()
                            squareSizeState.value = squareSize

                            val mat = org.opencv.core.Mat()
                            org.opencv.android.Utils.bitmapToMat(bitmap, mat)

                            val (rectifiedMat, corners) = pipelineManager.processFrameAndGetRectified(
                                mat,
                                yoloCornerDetector!!,
                                this@MainActivity
                            )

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

    @OptIn(ExperimentalFoundationApi::class)
    @Composable
    fun MainScreen() {
        val context = LocalContext.current
        val prefs = remember { context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE) }

        var savedIp by remember {
            mutableStateOf(prefs.getString(KEY_PC_IP, "") ?: "")
        }

        var showIpDialog by remember { mutableStateOf(savedIp.isEmpty()) }
        var tempIpInput by remember { mutableStateOf(savedIp) }

        val configuration = LocalConfiguration.current
        val screenWidthDp = configuration.screenWidthDp.dp

        var viewWidth by remember { mutableStateOf(0f) }
        var viewHeight by remember { mutableStateOf(0f) }
        val scale =
            if (viewWidth > 0f && squareSizeState.value > 0f) viewWidth / squareSizeState.value else 1f

        var isStreaming by remember { mutableStateOf(false) }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black),
            contentAlignment = Alignment.Center
        ) {
            // カメラプレビュー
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

                    val corners = detectedCornersState.value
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

            // 画面上部：ロゴ ＆ タイトルヘッダー（タップでIP変更ダイアログを表示）
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(top = 24.dp),
                contentAlignment = Alignment.TopCenter
            ) {
                Surface(
                    color = Color(0xAA11221B),
                    shape = MaterialTheme.shapes.medium,
                    modifier = Modifier
                        .padding(horizontal = 16.dp)
                        .clickable {
                            tempIpInput = savedIp
                            showIpDialog = true
                        }
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        // 白地ロゴ画像をダークテーマに合わせるため色反転フィルターを適用
                        androidx.compose.foundation.Image(
                            painter = painterResource(id = R.drawable.goban_viewer_logo),
                            contentDescription = "Logo",
                            colorFilter = ColorFilter.colorMatrix(
                                ColorMatrix(
                                    floatArrayOf(
                                        -1f, 0f, 0f, 0f, 255f,
                                        0f, -1f, 0f, 0f, 255f,
                                        0f, 0f, -1f, 0f, 255f,
                                        0f, 0f, 0f, 1f, 0f
                                    )
                                )
                            ),
                            modifier = Modifier.size(24.dp)
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = "GobanViewer",
                            color = Color(0xFFD1F7E2),
                            fontSize = 18.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Spacer(modifier = Modifier.width(12.dp))
                        Text(
                            text = if (savedIp.isNotEmpty()) "[$savedIp]" else "[未設定]",
                            color = Color(0xFF80CBC4),
                            fontSize = 13.sp
                        )
                    }
                }
            }

            // 下部コントロールボタン：READY（単押し） ⇄ ABORT（長押し）
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(bottom = 32.dp),
                contentAlignment = Alignment.BottomCenter
            ) {
                val buttonShape = RoundedCornerShape(50)
                val buttonColor = if (!isStreaming) Color(0xFF4CAF50) else Color(0xFFE53935)
                Box(
                    modifier = Modifier
                        .clip(buttonShape)
                        .background(buttonColor)
                        .combinedClickable(
                            onClick = {
                                if (!isStreaming) {
                                    if (savedIp.isEmpty()) {
                                        tempIpInput = ""
                                        showIpDialog = true
                                    } else {
                                        networkClient.sendReadySignal(savedIp)
                                        isStreaming = true
                                    }
                                }
                            },
                            onLongClick = {
                                if (isStreaming) {
                                    isStreaming = false
                                    Toast.makeText(
                                        context,
                                        "対局記録を中断しました",
                                        Toast.LENGTH_SHORT
                                    ).show()
                                }
                            }
                        )
                        .padding(horizontal = 24.dp, vertical = 12.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = if (!isStreaming) "READY (準備完了)" else "ABORT (長押しで中断)",
                        color = Color.White,
                        fontWeight = FontWeight.Bold,
                        fontSize = 15.sp
                    )
                }
            }

            // IPアドレス設定・切替ダイアログ（USB接続用 127.0.0.1 と Wi-Fi用IPを切り替え可能）
            if (showIpDialog) {
                AlertDialog(
                    onDismissRequest = { if (savedIp.isNotEmpty()) showIpDialog = false },
                    title = { Text(text = "接続先PCアドレスの設定") },
                    text = {
                        Column {
                            Text(text = "Wi-Fi接続用IPを入力するか、USB接続用プリセットを選択してください。")
                            Spacer(modifier = Modifier.height(12.dp))

                            OutlinedButton(
                                onClick = {
                                    tempIpInput = "127.0.0.1"
                                },
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Text("💻 USB接続用 (127.0.0.1) をセット")
                            }

                            Spacer(modifier = Modifier.height(12.dp))

                            OutlinedTextField(
                                value = tempIpInput,
                                onValueChange = { tempIpInput = it },
                                label = { Text("PCのIPアドレス (例: 192.168.40.120)") },
                                singleLine = true,
                                modifier = Modifier.fillMaxWidth()
                            )
                        }
                    },
                    confirmButton = {
                        Button(
                            onClick = {
                                if (tempIpInput.isNotBlank()) {
                                    savedIp = tempIpInput.trim()
                                    prefs.edit().putString(KEY_PC_IP, savedIp).apply()
                                    showIpDialog = false
                                    Toast.makeText(
                                        context,
                                        "接続先を [$savedIp] に保存しました",
                                        Toast.LENGTH_SHORT
                                    ).show()
                                } else {
                                    Toast.makeText(
                                        context,
                                        "有効なIPを入力してください",
                                        Toast.LENGTH_SHORT
                                    ).show()
                                }
                            }
                        ) {
                            Text("保存して適用")
                        }
                    },
                    dismissButton = {
                        if (savedIp.isNotEmpty()) {
                            TextButton(onClick = { showIpDialog = false }) {
                                Text("キャンセル")
                            }
                        }
                    }
                )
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
