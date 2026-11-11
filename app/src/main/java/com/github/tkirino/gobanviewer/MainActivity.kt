// ファイル名: com/github/tkirino/gobanviewer/MainActivity.kt
package com.github.tkirino.gobanviewer

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageProxy
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.github.tkirino.gobanviewer.camera.CameraManager
import com.github.tkirino.gobanviewer.network.NetworkClient
import com.github.tkirino.gobanviewer.ui.theme.GobanViewerTheme
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {

    private lateinit var cameraExecutor: ExecutorService
    private var previewViewInstance: PreviewView? = null
    private lateinit var cameraManager: CameraManager

    // NetworkClientの初期化
    private val networkClient = NetworkClient { success, message ->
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
        cameraExecutor = Executors.newSingleThreadExecutor()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        setContent {
            GobanViewerTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    MainScreen(
                        onStartServerClicked = {
                            triggerStartAction()
                        }
                    )
                }
            }
        }
    }

    private fun initCamera(viewFinder: PreviewView) {
        // CameraManagerの初期化（MainActivityをLifecycleOwnerとして渡すためthisを指定）
        cameraManager = CameraManager(this, this, viewFinder, cameraExecutor)
        cameraManager.startCamera { errorMsg ->
            Log.e("MainActivity", errorMsg)
            Toast.makeText(this, errorMsg, Toast.LENGTH_SHORT).show()
        }
    }

    private fun triggerStartAction() {
        if (!::cameraManager.isInitialized) {
            Toast.makeText(this, "カメラが初期化されていません", Toast.LENGTH_SHORT).show()
            return
        }

        // カメラから実画像をキャプチャ
        cameraManager.takePicture(
            onSuccess = { imageProxy ->
                try {
                    // ImageProxyをBitmapに変換
                    val bitmap = imageProxyToBitmap(imageProxy)
                    imageProxy.close() // 必ず閉じます

                    if (bitmap != null) {
                        // 1. プレビュー用JPEGバイト配列の生成 (品質80%)
                        val jpegStream = ByteArrayOutputStream()
                        bitmap.compress(Bitmap.CompressFormat.JPEG, 80, jpegStream)
                        val jpegBytes = jpegStream.toByteArray()

                        // 2. 1000x1000盤面用PNGバイト配列の生成 (正方形トリミング ＆ 1000x1000リサイズ)
                        val squareBitmap = cropToSquareAndResize(bitmap, 1000)
                        val pngStream = ByteArrayOutputStream()
                        squareBitmap.compress(Bitmap.CompressFormat.PNG, 100, pngStream)
                        val pngBytes = pngStream.toByteArray()

                        // 3. サーバーへマルチパート送信
                        networkClient.sendStartWithImages(jpegBytes, pngBytes)
                    } else {
                        Toast.makeText(this, "画像のBitmap変換に失敗しました", Toast.LENGTH_SHORT).show()
                    }
                } catch (e: Exception) {
                    imageProxy.close()
                    Log.e("MainActivity", "画像処理エラー: ${e.message}")
                }
            },
            onError = { errorMsg ->
                Toast.makeText(this, errorMsg, Toast.LENGTH_SHORT).show()
            }
        )
    }

    /**
     * ImageProxyからBitmapへ変換するヘルパー関数
     */
    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        val buffer = image.planes[0].buffer
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return nilCheck(null)

        // 必要に応じて回転補正 (CameraXの画像向き調整)
        val rotationDegrees = image.imageInfo.rotationDegrees
        if (rotationDegrees != 0) {
            val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        }
        return bitmap
    }

    private fun nilCheck(b: Bitmap?): Bitmap? = b

    /**
     * 画像の中央を正方形に切り抜き、指定サイズ（例: 1000x1000）にリサイズする
     */
    private fun cropToSquareAndResize(bitmap: Bitmap, targetSize: Int): Bitmap {
        val width = bitmap.width
        val height = bitmap.height
        val minDim = minOf(width, height)
        val startX = (width - minDim) / 2
        val startY = (height - minDim) / 2

        // 中央正方形に切り抜き
        val squareBitmap = Bitmap.createBitmap(bitmap, startX, startY, minDim, minDim)
        // 1000x1000にリサイズ
        return Bitmap.createScaledBitmap(squareBitmap, targetSize, targetSize, true)
    }

    @Composable
    fun MainScreen(onStartServerClicked: () -> Unit) {
        val configuration = LocalConfiguration.current
        val screenWidthDp = configuration.screenWidthDp.dp

        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black),
            contentAlignment = Alignment.Center
        ) {
            // 画面幅に合わせた1:1の正方形プレビューエリア
            Box(
                modifier = Modifier
                    .size(screenWidthDp, screenWidthDp)
                    .align(Alignment.Center)
                    .background(Color.DarkGray)
                    .clipToBounds(),
                contentAlignment = Alignment.Center
            ) {
                AndroidView(
                    modifier = Modifier.fillMaxSize(),
                    factory = { ctx ->
                        PreviewView(ctx).apply {
                            scaleType = PreviewView.ScaleType.FILL_CENTER
                            previewViewInstance = this
                            initCamera(this) // カメラ初期化を紐付け
                        }
                    }
                )
            }

            // 下部の操作ボタン
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(bottom = 32.dp),
                contentAlignment = Alignment.BottomCenter
            ) {
                Button(
                    onClick = { onStartServerClicked() }
                ) {
                    Text(text = "サーバー起動 (START)")
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }
}
