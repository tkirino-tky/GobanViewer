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
import com.github.tkirino.gobanviewer.camera.CameraManager
import com.github.tkirino.gobanviewer.network.FramePushManager
import com.github.tkirino.gobanviewer.network.HttpServerManager
import com.github.tkirino.gobanviewer.network.NetworkClient
import com.github.tkirino.gobanviewer.ui.theme.GobanViewerTheme
import com.github.tkirino.gobanviewer.utils.ImageUtils
import org.opencv.core.Mat
import org.opencv.imgcodecs.Imgcodecs
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

class MainActivity : ComponentActivity() {

    private lateinit var cameraExecutor: ExecutorService
    private var previewViewInstance: PreviewView? = null
    private lateinit var cameraManager: CameraManager
    private var httpServerManager: HttpServerManager? = null

    private lateinit var pipelineManager: BoardPipelineManager

    private var detectedCornersState = mutableStateOf<List<org.opencv.core.Point>?>(null)
    private var squareSizeState = mutableStateOf(1000f)

    private var latestRectifiedMat: Mat? = null
    private var latestCorners: List<org.opencv.core.Point>? = null
    private val frameLock = Any()

    private var latestPreviewBytes: ByteArray? = null
    private val previewLock = Any()

    @Volatile
    private var isShuttingDown: Boolean = false

    private val PREF_NAME = "GobanViewerPrefs"
    private val KEY_PC_IP = "saved_pc_ip"

    private lateinit var networkClient: NetworkClient
    private lateinit var framePushManager: FramePushManager

    @Volatile
    private var lastReadyIp: String = ""

    // === READY_BEACON_FIELDS_START ===
    @Volatile
    private var isReadyBeaconActive: Boolean = false

    @Volatile
    private var suppressReadyToastInBeacon: Boolean = false

    private var readyBeaconExecutor: ScheduledExecutorService? = null
    private var readyBeaconFuture: ScheduledFuture<*>? = null
    // === READY_BEACON_FIELDS_END ===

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
        pipelineManager = BoardPipelineManager(this)

        if (ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        networkClient = NetworkClient { success, message ->
            Log.d("MainActivity", "READY送信結果($success): $message")
            if (!suppressReadyToastInBeacon) {
                runOnUiThread {
                    if (!isShuttingDown && !isFinishing && !isDestroyed) {
                        Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }
        framePushManager = FramePushManager(networkClient)

        httpServerManager = HttpServerManager(
            port = 8080,
            onGetPreview = {
                if (isShuttingDown) return@HttpServerManager null
                var bytes: ByteArray? = null
                synchronized(previewLock) {
                    bytes = latestPreviewBytes
                }
                bytes ?: pipelineManager.getLatestPreviewJpeg()
            },
            onGetSnapshot = {
                if (isShuttingDown) return@HttpServerManager null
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
                            } else {
                                // latestRectifiedMat はすでに BGR 順のためチャネル入替を行わない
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
                pngBytes ?: pipelineManager.getLatestRectifiedPng()
            },
            onCommandReceived = { command ->
                Log.d("MainActivity", "PCからのコマンド受信: $command")
                if (command.trim().equals("START", ignoreCase = true)) {
                    Log.i("MainActivity", "CMD_START_ENTER: stopReadyBeacon & onStartReceived")
                    stopReadyBeacon()
                    pipelineManager.onStartReceived()
                    framePushManager.setTargetIp(lastReadyIp)
                    framePushManager.start(
                        getSeq = { pipelineManager.getLatestRectifiedSeq() },
                        getPng = { pipelineManager.getLatestRectifiedPng() },
                        isStopped = { isShuttingDown }
                    )
                }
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

    private fun initCamera(viewFinder: PreviewView) {
        cameraManager = CameraManager(this, this, viewFinder, cameraExecutor)

        cameraManager.startCamera(
            onFrameAnalyzed = { imageProxy ->
                try {
                    if (isShuttingDown || isFinishing || isDestroyed) {
                        return@startCamera
                    }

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
                                if (!isShuttingDown) {
                                    latestPreviewBytes = jpegBytes
                                }
                            }
                        } catch (e: Exception) {
                            Log.e("MainActivity", "プレビュー用JPEG生成エラー", e)
                        }

                        if (isShuttingDown || isFinishing || isDestroyed) {
                            bitmap.recycle()
                            return@startCamera
                        }

                        val width = bitmap.width
                        val height = bitmap.height
                        val squareSize = minOf(width, height).toFloat()
                        squareSizeState.value = squareSize

                        pipelineManager.processBitmap(bitmap)

                        val latestPng = pipelineManager.getLatestRectifiedPng()
                        val corners = pipelineManager.getLatestCorners()

                        if (latestPng != null && !isShuttingDown) {
                            val matOfByte = org.opencv.core.MatOfByte(*latestPng)
                            val decodedMat = Imgcodecs.imdecode(matOfByte, Imgcodecs.IMREAD_COLOR)
                            matOfByte.release()

                            synchronized(frameLock) {
                                if (!isShuttingDown) {
                                    latestRectifiedMat?.release()
                                    latestRectifiedMat = decodedMat
                                    latestCorners = corners
                                } else {
                                    decodedMat.release()
                                }
                            }
                        }

                        runOnUiThread {
                            if (!isShuttingDown && !isFinishing && !isDestroyed) {
                                detectedCornersState.value = corners
                            }
                        }

                        bitmap.recycle()
                    }
                } catch (e: Exception) {
                    if (!isShuttingDown) {
                        Log.e("MainActivity", "フレーム解析エラー: ${e.message}")
                    }
                } finally {
                    imageProxy.close()
                }
            },
            onError = { errorMsg ->
                if (!isShuttingDown) {
                    Log.e("MainActivity", errorMsg)
                    Toast.makeText(this, errorMsg, Toast.LENGTH_SHORT).show()
                }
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

                    // bitmap(例: 480x640)から正方形(480x480)を切り出した場合の上端Yオフセット
                    val cropTopOffset = ((640f - squareSizeState.value) / 2f).coerceAtLeast(0f)

                    fun toOffset(p: org.opencv.core.Point) = Offset(
                        p.x.toFloat() * scale,
                        (p.y.toFloat() - cropTopOffset) * scale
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
                                        lastReadyIp = savedIp.trim()
                                        pipelineManager.onReadyPressed()
                                        isReadyBeaconActive = true
                                        sendReadySignal(savedIp, showToast = true)
                                        startReadyBeacon(savedIp)
                                        isStreaming = true
                                    }
                                }
                            },
                            onLongClick = {
                                if (isStreaming) {
                                    framePushManager.stop()
                                    stopReadyBeacon()
                                    pipelineManager.onAbortOrReset()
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

    private fun sendReadySignal(ip: String, showToast: Boolean) {
        suppressReadyToastInBeacon = !showToast
        try {
            networkClient.sendReadySignal(ip)
        } catch (e: Exception) {
            Log.w("MainActivity", "READY送信失敗: ${e.message}")
        }
    }

    private fun startReadyBeacon(ip: String) {
        stopReadyBeacon()
        isReadyBeaconActive = true
        val exec = Executors.newSingleThreadScheduledExecutor { r ->
            Thread(r, "ReadyBeacon").apply { isDaemon = true }
        }
        readyBeaconExecutor = exec
        readyBeaconFuture = exec.scheduleWithFixedDelay({
            if (isShuttingDown || !isReadyBeaconActive) return@scheduleWithFixedDelay
            sendReadySignal(ip, showToast = false)
        }, 2500L, 2500L, TimeUnit.MILLISECONDS)
    }

    private fun stopReadyBeacon() {
        isReadyBeaconActive = false
        readyBeaconFuture?.cancel(false)
        readyBeaconFuture = null
        readyBeaconExecutor?.shutdownNow()
        readyBeaconExecutor = null
        suppressReadyToastInBeacon = false
    }

    override fun onDestroy() {
        isShuttingDown = true
        framePushManager.stop()
        stopReadyBeacon()
        httpServerManager?.stop()
        pipelineManager.release()
        cameraExecutor.shutdown()
        synchronized(frameLock) {
            latestRectifiedMat?.release()
            latestRectifiedMat = null
        }
        super.onDestroy()
    }
}
