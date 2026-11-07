package com.github.tkirino.gobanviewer

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Button
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.github.tkirino.gobanviewer.camera.CameraManager
import com.github.tkirino.gobanviewer.network.HttpServerManager
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var viewFinder: PreviewView
    private lateinit var btnStartServer: Button // スタートボタン
    private lateinit var cameraExecutor: ExecutorService

    private lateinit var cameraManager: CameraManager
    private var httpServerManager: HttpServerManager? = null

    private var isServerRunning = false

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            cameraManager.startCamera { errorMsg ->
                showToast(errorMsg)
            }
        } else {
            showToast("カメラの権限が拒否されました。")
            finish()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        viewFinder = findViewById(R.id.viewFinder)
        btnStartServer = findViewById(R.id.btnCapture) // ボタンを兼用（必要に応じてXML側で文言変更も可）
        btnStartServer.text = "サーバー起動 (Start)"

        cameraExecutor = Executors.newSingleThreadExecutor()

        // カメラマネージャーの初期化
        cameraManager = CameraManager(this, this, viewFinder, cameraExecutor)

        // カメラ権限の確認と起動
        if (allPermissionsGranted()) {
            cameraManager.startCamera { errorMsg ->
                showToast(errorMsg)
            }
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        // スタートボタン（一度押せばサーバーが立ち上がり、あとはPC主導で制御）
        btnStartServer.setOnClickListener {
            if (!isServerRunning) {
                startHttpServer()
            } else {
                showToast("すでにサーバーは稼働中です。")
            }
        }
    }

    /**
     * HTTPサーバーを起動し、PCからの要求（プレビュー/スナップショット/コマンド）に備える
     */
    private fun startHttpServer() {
        httpServerManager = HttpServerManager(
            port = 8080,
            onGetPreview = {
                // TODO: プレビュー用の軽量JPEGバイト配列を返す処理
                // 今回はシンプルに、最新フレームを縮小してJPEGにしたものを返すように拡張できます
                null
            },
            onGetSnapshot = {
                // 高解像度PNGスナップショットの生成（同期的に撮影・処理して返す）
                // ※ 実際の実装では同期処理へのブリッジが必要になるため、次回の調整ポイントにします
                null
            },
            onCommandReceived = { command ->
                showToast("コマンド受信: $command")
                // 例: {"action": "START"} や {"action": "ABORT"} の処理
            }
        )

        httpServerManager?.start()
        isServerRunning = true
        btnStartServer.text = "待機中 (Server Running)"
        btnStartServer.isEnabled = false // 一度押したらスマホ側からの操作は不要にする

        showToast("HTTPサーバーを起動しました (Port 8080)")
    }

    private fun showToast(message: String) {
        runOnUiThread {
            Toast.makeText(baseContext, message, Toast.LENGTH_SHORT).show()
        }
    }

    private fun allPermissionsGranted() = ContextCompat.checkSelfPermission(
        baseContext, Manifest.permission.CAMERA
    ) == PackageManager.PERMISSION_GRANTED

    override fun onDestroy() {
        super.onDestroy()
        httpServerManager?.stop()
        cameraExecutor.shutdown()
    }
}