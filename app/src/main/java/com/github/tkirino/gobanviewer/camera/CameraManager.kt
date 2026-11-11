// ファイル名: app/src/main/java/com/github/tkirino/gobanviewer/camera/CameraManager.kt
package com.github.tkirino.gobanviewer.camera

import android.content.Context
import androidx.activity.ComponentActivity // ← AppCompatActivityの代わりにこちらをインポート
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.ExecutorService

class CameraManager(
    private val context: Context,
    private val activity: ComponentActivity, // ← ここを ComponentActivity に変更[cite: 6]
    private val viewFinder: PreviewView,
    private val cameraExecutor: ExecutorService
) {
    private var imageCapture: ImageCapture? = null

    fun startCamera(onError: (String) -> Unit) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)

        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder()
                .build()
                .also {
                    it.setSurfaceProvider(viewFinder.surfaceProvider)
                }

            imageCapture = ImageCapture.Builder().build()
            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    activity, cameraSelector, preview, imageCapture
                )
            } catch (exc: Exception) {
                onError("カメラの起動に失敗しました: ${exc.message}")
            }

        }, ContextCompat.getMainExecutor(context))
    }

    fun takePicture(
        onSuccess: (ImageProxy) -> Unit,
        onError: (String) -> Unit
    ) {
        val capture = imageCapture ?: run {
            onError("カメラが初期化されていません。")
            return
        }

        capture.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    onSuccess(image)
                }

                override fun onError(exc: ImageCaptureException) {
                    onError("撮影失敗: ${exc.message}")
                }
            }
        )
    }
}
