package com.github.tkirino.gobanviewer

import BorderInterferenceProbe
import android.content.Context
import android.graphics.Bitmap
import android.os.Environment
import android.os.SystemClock
import android.util.Log
import com.github.tkirino.gobanreader.vision.YoloCornerDetector
import com.github.tkirino.gobanviewer.config.DebugConfig
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt

class BoardPipelineManager(
    context: Context,
    private val previewWidth: Int = 480,
    private val previewHeight: Int = 480,
    private val rectifiedSize: Int = 1000
) {
    companion object {
        private const val TAG = "BoardPipelineManager"
        private const val YOLO2_MODEL_ASSET = "board_corner_model2.tflite"
        private const val MIN_QUAD_AREA_RATIO = 0.08
        private const val MAX_QUAD_AREA_RATIO = 0.96
        private const val MIN_QUAD_SIDE_PX = 80.0
        private const val MAX_CORNER_STEP_PX = 180.0
        private const val CORNER_STALE_MS = 5000L
        private const val YOLO_SAMPLE_INTERVAL_MS = 250L
        private const val GRID_SPAN_UNITS = 19.5
        private const val WOOD_BAND_UNITS = 0.5
        private const val CNN_THRESHOLD = 0.3f
        private const val SAVE_SENT_IMAGES = false
        private const val SAVE_BLOCKED_IMAGES = false
    }

    private data class FrameTask(
        val seq: Long,
        val bitmap: Bitmap
    )

    private data class CalibrationAnchor(
        val seq: Long,
        val timestampMs: Long,
        val bitmap: Bitmap,
        val yoloCorners: List<Point>
    )

    private val appContext = context.applicationContext
    private val cornerInterpreter: Interpreter? = createCornerInterpreter(appContext, "board_corner_model.tflite")
    private val cornerDetector: YoloCornerDetector? = cornerInterpreter?.let { YoloCornerDetector(it) }

    // 較正専用YOLO2（START受信時の初回1回のみ使用し、完了後は解放/抑止）
    private var yolo2Interpreter: Interpreter? = null
    private var yolo2Detector: YoloCornerDetector? = null
    private val calibrationLock = Any()
    private var anchorFrame: CalibrationAnchor? = null
    private var yolo2CalibrationDone: Boolean = false
    private var yolo2CalibrationInProgress: Boolean = false
    private var yolo2RatioDenominator: Double? = null

    private val interferenceCnnDetector = InterferenceCnnDetector(
        context = appContext,
        assetName = "detect_interference_float32.tflite",
        threshold = CNN_THRESHOLD
    )

    private val woodBandThicknessPx: Int = max(
        4,
        ((rectifiedSize.toDouble() / GRID_SPAN_UNITS) * WOOD_BAND_UNITS).roundToInt()
    )

    private val interferenceProbe = BorderInterferenceProbe(
        borderThickness = woodBandThicknessPx,
        segDistSqThreshold = 3500.0,
        minChangedSegments = 3,
        singleChangeConfirmFrames = 2,
        saveInterferenceImage = DebugConfig.DEBUG_SAVE_INTERFERENCE,
        saveBottomSpacetime = true
    )

    private val bulletinBoard = CornerBulletinBoard()
    private val isReleased = AtomicBoolean(false)
    private val submittedSeq = AtomicLong(0L)

    // YOLO：本流から一定間隔で渡されたクローンを廃物利用して掲示板へ書くだけ
    private val yoloExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "YoloCornerWorker").apply { isDaemon = true }
    }
    private val yoloLock = Any()
    private var pendingYoloTask: FrameTask? = null
    private var yoloScheduled: Boolean = false
    private var lastYoloSampleMs: Long = 0L
    private var lastYoloPostLogMs: Long = 0L

    // 較正専用ワーカー（START受信時に退避フレームへYOLO2を1回だけ実行）
    private val calibrationExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "Yolo2CalibrationWorker").apply { isDaemon = true }
    }

    // 本流：掲示板の最新座標を読んで処理（無ければアイドリング）
    private val pipelineExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BoardPipelineWorker").apply { isDaemon = true }
    }
    private val pipelineLock = Any()
    private var pendingPipelineTask: FrameTask? = null
    private var pipelineScheduled: Boolean = false

    private val sessionLock = Any()
    private var currentSessionFolderName: String = createSessionFolderName()

    private val frameLock = Any()
    private var latestPreviewJpeg: ByteArray? = null
    private var latestRectifiedPng: ByteArray? = null
    private var latestRectifiedSeq: Long = 0L
    private var latestCorners: List<Point>? = null
    private var latestInferenceMs: Long = 0L
    private var latestFrameTimestampMs: Long = 0L

    private var lastValidCorners: List<Point>? = null
    private var lastValidTimestampMs: Long = 0L
    private var lastRejectedLogMs: Long = 0L
    private var lastInterferenceLogMs: Long = 0L

    private var rejectedCounter: Long = 0L
    private var interferenceCounter: Long = 0L
    private var sentCounter: Long = 0L

    private fun createSessionFolderName(): String {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.JAPAN).format(Date())
        return "session_$stamp"
    }

    private fun startNewSessionFolder(): File? {
        synchronized(sessionLock) {
            currentSessionFolderName = createSessionFolderName()
            if (DebugConfig.DEBUG_SAVE_REJECTED) {
                val dir = getSessionRejectedDirLocked()
                if (!dir.exists()) dir.mkdirs()
                Log.d(TAG, "Rejected画像セッション保存先: ${dir.absolutePath}")
            }
            if (SAVE_SENT_IMAGES) {
                val sentDir = getSessionSentDirLocked()
                if (!sentDir.exists()) sentDir.mkdirs()
                Log.d(TAG, "合格(送信候補)画像セッション保存先: ${sentDir.absolutePath}")
            }
            if (SAVE_BLOCKED_IMAGES) {
                val blockedDir = getSessionBlockedDirLocked()
                if (!blockedDir.exists()) blockedDir.mkdirs()
                Log.d(TAG, "不合格(ブロック)画像セッション保存先: ${blockedDir.absolutePath}")
            }
            return if (DebugConfig.DEBUG_SAVE_REJECTED) getSessionRejectedDirLocked() else null
        }
    }

    private fun getSessionRejectedDirLocked(): File =
        File(File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "GobanViewer_Rejected"), currentSessionFolderName)

    private fun getSessionSentDirLocked(): File =
        File(File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "GobanViewer_Sent"), currentSessionFolderName)

    private fun getSessionBlockedDirLocked(): File =
        File(File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "GobanViewer_Blocked"), currentSessionFolderName)

    private fun getOrCreateSessionRejectedDir(): File = synchronized(sessionLock) {
        getSessionRejectedDirLocked().apply { if (!exists()) mkdirs() }
    }

    private fun getOrCreateSessionSentDir(): File = synchronized(sessionLock) {
        getSessionSentDirLocked().apply { if (!exists()) mkdirs() }
    }

    private fun getOrCreateSessionBlockedDir(): File = synchronized(sessionLock) {
        getSessionBlockedDirLocked().apply { if (!exists()) mkdirs() }
    }

    private fun createCornerInterpreter(
        ctx: Context,
        modelAssetName: String = "board_corner_model.tflite"
    ): Interpreter? {
        return try {
            ctx.assets.openFd(modelAssetName).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    val channel = fis.channel
                    val buffer: MappedByteBuffer = channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        afd.startOffset,
                        afd.declaredLength
                    )
                    Log.d(TAG, "コーナー検出モデル読込成功: $modelAssetName")
                    Interpreter(buffer)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "コーナー検出用モデルの読込に失敗: $modelAssetName", e)
            null
        }
    }

    fun onReadyPressed() {
        syncDebugSaveFlags()
        startNewSessionFolder()
        resetCalibrationStateLocked()
        interferenceProbe.onReadyPressed()
    }

    fun onAbortOrReset() {
        syncDebugSaveFlags()
        interferenceProbe.onAbortOrReset()
        resetCalibrationStateLocked()
        bulletinBoard.clear()
    }

    /**
     * PCからSTARTを受信した際に呼ぶ。
     * 退避しておいた初回YOLO確定フレームをそのままYOLO2へ1回だけ渡し、較正を完結させる。
     */
    fun onStartReceived() {
        if (isReleased.get()) return
        val anchorToRun: CalibrationAnchor = synchronized(calibrationLock) {
            if (yolo2CalibrationDone || yolo2CalibrationInProgress) {
                Log.d(TAG, "YOLO2較正は実行済みまたは進行中のためスキップ")
                null
            } else {
                val current = anchorFrame
                if (current == null || current.bitmap.isRecycled) {
                    Log.w(TAG, "START受信時に退避済みYOLOフレームがありません")
                    null
                } else {
                    yolo2CalibrationInProgress = true
                    current
                }
            }
        } ?: return

        calibrationExecutor.execute {
            try {
                runOneShotYolo2Calibration(anchorToRun)
            } catch (e: Throwable) {
                Log.e(TAG, "YOLO2較正中に例外が発生: seq=${anchorToRun.seq}", e)
                synchronized(calibrationLock) {
                    yolo2CalibrationInProgress = false
                }
            }
        }
    }

    private fun runOneShotYolo2Calibration(anchor: CalibrationAnchor) {
        if (isReleased.get()) return
        val bgrFull = bitmapToBgrMat(anchor.bitmap)
        try {
            val interpreter = createCornerInterpreter(appContext, YOLO2_MODEL_ASSET)
            val detector = interpreter?.let { YoloCornerDetector(it) }
            if (detector == null) {
                Log.w(TAG, "YOLO2モデル未配置または読込失敗のため較正をスキップ: $YOLO2_MODEL_ASSET")
                synchronized(calibrationLock) {
                    yolo2CalibrationInProgress = false
                }
                return
            }

            val guideRect = Rect(0, 0, bgrFull.cols(), bgrFull.rows())
            val yolo2Corners = detector.detectCorners(bgrFull, guideRect)?.corners
            interpreter.close()

            if (yolo2Corners == null || yolo2Corners.size != 4) {
                Log.w(TAG, "YOLO2較正失敗(4点未検出): seq=${anchor.seq}")
                synchronized(calibrationLock) {
                    yolo2CalibrationInProgress = false
                }
                return
            }

            val ratioDenom = computeRatioDenominator(anchor.yoloCorners, yolo2Corners)
            synchronized(calibrationLock) {
                yolo2RatioDenominator = ratioDenom
                yolo2CalibrationDone = true
                yolo2CalibrationInProgress = false
                // 較正完了後は退避フレームを破棄してメモリを解放
                if (!anchor.bitmap.isRecycled) {
                    anchor.bitmap.recycle()
                }
                if (anchorFrame === anchor) {
                    anchorFrame = null
                }
            }
            Log.i(
                TAG,
                "YOLO2較正完了(1回のみ): seq=${anchor.seq}, ratioDenom=${ratioDenom?.let { "%.4f".format(Locale.US, it) } ?: "N/A"}"
            )
        } finally {
            bgrFull.release()
        }
    }

    private fun computeRatioDenominator(yoloCorners: List<Point>, yolo2Corners: List<Point>): Double? {
        val orderedYolo = orderQuadClockwise(yoloCorners) ?: return null
        val orderedYolo2 = orderQuadClockwise(yolo2Corners) ?: return null
        val area1 = polygonArea(orderedYolo)
        val area2 = polygonArea(orderedYolo2)
        if (area1 <= 1.0 || area2 <= 1.0) return null
        return kotlin.math.sqrt(area2 / area1)
    }

    private fun cacheCalibrationAnchorIfNeeded(bitmap: Bitmap, seq: Long, nowMs: Long, corners: List<Point>) {
        val cfg = bitmap.config ?: Bitmap.Config.ARGB_8888
        synchronized(calibrationLock) {
            if (yolo2CalibrationDone || yolo2CalibrationInProgress) return
            if (anchorFrame != null) return // 最初の確定フレームを保持し、以降は上書きしない
            val copy = bitmap.copy(cfg, false) ?: return
            anchorFrame = CalibrationAnchor(
                seq = seq,
                timestampMs = nowMs,
                bitmap = copy,
                yoloCorners = corners.map { Point(it.x, it.y) }
            )
            Log.d(TAG, "初回YOLO確定フレームを較正用に退避: seq=$seq")
        }
    }

    private fun resetCalibrationStateLocked() {
        synchronized(calibrationLock) {
            anchorFrame?.let {
                if (!it.bitmap.isRecycled) it.bitmap.recycle()
            }
            anchorFrame = null
            yolo2CalibrationDone = false
            yolo2CalibrationInProgress = false
            yolo2RatioDenominator = null
            yolo2Detector = null
            yolo2Interpreter?.close()
            yolo2Interpreter = null
        }
    }

    private fun syncDebugSaveFlags() {
        try {
            val field = BorderInterferenceProbe::class.java.getDeclaredField("saveInterferenceImage")
            field.isAccessible = true
            field.setBoolean(interferenceProbe, DebugConfig.DEBUG_SAVE_INTERFERENCE)
        } catch (_: Exception) {
        }
    }

    fun processBitmap(bitmap: Bitmap) {
        if (isReleased.get() || bitmap.isRecycled) return
        val cfg = bitmap.config ?: Bitmap.Config.ARGB_8888
        val seq = submittedSeq.incrementAndGet()
        val nowMs = SystemClock.elapsedRealtime()

        // 1. 本流用フレームを投入（最新のみ保持）
        val pipelineCopy = bitmap.copy(cfg, false) ?: return
        enqueueLatest(
            lock = pipelineLock,
            getPending = { pendingPipelineTask },
            setPending = { pendingPipelineTask = it },
            getScheduled = { pipelineScheduled },
            setScheduled = { pipelineScheduled = it },
            task = FrameTask(seq, pipelineCopy),
            executor = pipelineExecutor,
            loop = ::drainPipelineLoop
        )

        // 2. YOLO用は一定間隔でクローンを廃物利用（繁忙時はスキップ）
        val shouldSampleYolo = synchronized(yoloLock) {
            if (yoloScheduled || pendingYoloTask != null) {
                false
            } else if ((nowMs - lastYoloSampleMs) >= YOLO_SAMPLE_INTERVAL_MS) {
                lastYoloSampleMs = nowMs
                true
            } else {
                false
            }
        }
        if (shouldSampleYolo) {
            bitmap.copy(cfg, false)?.let { yoloClone ->
                enqueueLatest(
                    lock = yoloLock,
                    getPending = { pendingYoloTask },
                    setPending = { pendingYoloTask = it },
                    getScheduled = { yoloScheduled },
                    setScheduled = { yoloScheduled = it },
                    task = FrameTask(seq, yoloClone),
                    executor = yoloExecutor,
                    loop = ::drainYoloLoop
                )
            }
        }
    }

    private fun enqueueLatest(
        lock: Any,
        getPending: () -> FrameTask?,
        setPending: (FrameTask?) -> Unit,
        getScheduled: () -> Boolean,
        setScheduled: (Boolean) -> Unit,
        task: FrameTask,
        executor: java.util.concurrent.ExecutorService,
        loop: () -> Unit
    ) {
        synchronized(lock) {
            if (isReleased.get()) {
                if (!task.bitmap.isRecycled) task.bitmap.recycle()
                return
            }
            getPending()?.let { old ->
                if (!old.bitmap.isRecycled) old.bitmap.recycle()
            }
            setPending(task)
            if (!getScheduled()) {
                setScheduled(true)
                executor.execute(loop)
            }
        }
    }

    private fun drainYoloLoop() {
        while (!isReleased.get()) {
            val task = synchronized(yoloLock) {
                val t = pendingYoloTask
                if (t == null) {
                    yoloScheduled = false
                    null
                } else {
                    pendingYoloTask = null
                    t
                }
            } ?: break

            try {
                runYoloOnly(task.bitmap, task.seq)
            } catch (e: Throwable) {
                Log.e(TAG, "YoloCornerWorker 例外: seq=${task.seq}", e)
            } finally {
                if (!task.bitmap.isRecycled) task.bitmap.recycle()
            }
        }
    }

    private fun runYoloOnly(bitmap: Bitmap, seq: Long) {
        val nowMs = SystemClock.elapsedRealtime()
        val bgrFull = bitmapToBgrMat(bitmap)
        try {
            val guideRect = Rect(0, 0, bgrFull.cols(), bgrFull.rows())
            val corners = cornerDetector?.detectCorners(bgrFull, guideRect)?.corners
            bulletinBoard.postCorners(seq = seq, timestampMs = nowMs, corners = corners)
            if (corners != null && corners.size == 4) {
                val ordered = orderQuadClockwise(corners)
                if (ordered != null) {
                    cacheCalibrationAnchorIfNeeded(bitmap, seq, nowMs, ordered)
                }
            }
            if (nowMs - lastYoloPostLogMs >= 1000L || corners == null) {
                lastYoloPostLogMs = nowMs
                Log.d(TAG, "YOLO_POST seq=$seq corners=${corners?.size ?: 0}")
            }
        } finally {
            bgrFull.release()
        }
    }

    private fun drainPipelineLoop() {
        while (!isReleased.get()) {
            val task = synchronized(pipelineLock) {
                val t = pendingPipelineTask
                if (t == null) {
                    pipelineScheduled = false
                    null
                } else {
                    pendingPipelineTask = null
                    t
                }
            } ?: break

            try {
                runPipelineFromBulletin(task.bitmap, task.seq)
            } catch (e: Throwable) {
                Log.e(TAG, "BoardPipelineWorker 例外: seq=${task.seq}", e)
            } finally {
                if (!task.bitmap.isRecycled) task.bitmap.recycle()
            }
        }
    }

    private fun runPipelineFromBulletin(bitmap: Bitmap, currentSeq: Long) {
        val tStart = SystemClock.elapsedRealtime()
        val entry = bulletinBoard.readCorners()

        // 掲示板に未投稿、または期限切れならアイドリング
        val rawCorners = entry.corners
        if (rawCorners == null || rawCorners.size != 4) {
            return
        }
        if ((tStart - entry.timestampMs) > CORNER_STALE_MS) {
            return
        }

        val bgrFull = bitmapToBgrMat(bitmap)
        try {
            val validatedCorners = validateAndStabilizeCorners(
                rawCorners = rawCorners,
                srcWidth = bgrFull.cols(),
                srcHeight = bgrFull.rows(),
                nowMs = tStart
            )
            if (validatedCorners == null) {
                rejectedCounter++
                if (DebugConfig.DEBUG_SAVE_REJECTED) {
                    saveRejectedFrame(bgrFull, rawCorners, currentSeq)
                }
                if (tStart - lastRejectedLogMs >= 1000L) {
                    lastRejectedLogMs = tStart
                    Log.w(TAG, "不正検出のため破棄: seq=$currentSeq, rejectedTotal=$rejectedCounter")
                }
                return
            }

            val copiedCorners = validatedCorners.map { Point(it.x, it.y) }
            val jpegBytes = buildPreviewJpeg(bgrFull, validatedCorners)

            // コーナー確定時点で最新枠を先行公開（緑枠描画用）
            synchronized(frameLock) {
                latestCorners = copiedCorners
                latestPreviewJpeg = jpegBytes
                latestFrameTimestampMs = tStart
            }

            val rectifiedBgr = warpBoard(bgrFull, validatedCorners, rectifiedSize)
            if (rectifiedBgr.empty()) {
                rectifiedBgr.release()
                return
            }

            val isProbeInterference = interferenceProbe.observe(
                rectifiedMat = rectifiedBgr,
                corners = validatedCorners,
                sourceSeq = currentSeq,
                frameTimestampMs = tStart
            )
            val cnnResult = interferenceCnnDetector.evaluateRectifiedBgr(rectifiedBgr)

            if (cnnResult.blocked) {
                interferenceCounter++
                if (SAVE_BLOCKED_IMAGES) {
                    saveBlockedJpg(
                        srcBgr = rectifiedBgr,
                        seq = currentSeq,
                        leftProb = cnnResult.leftProb,
                        rightProb = cnnResult.rightProb,
                        maxProb = cnnResult.maxProb,
                        hitEdge = cnnResult.hitEdge,
                        reason = cnnResult.reason
                    )
                }
                rectifiedBgr.release()
                if (tStart - lastInterferenceLogMs >= 1000L) {
                    lastInterferenceLogMs = tStart
                    Log.d(
                        TAG,
                        "INTERFERENCE抑止(CNN): seq=$currentSeq, total=$interferenceCounter, probeShadow=$isProbeInterference, edge=${cnnResult.hitEdge}, max=${"%.3f".format(cnnResult.maxProb)}"
                    )
                }
                return
            }

            val pngBytes = encodePng(rectifiedBgr)
            Log.d(TAG, "RECTIFIED_READY seq=$currentSeq bytes=${pngBytes.size} sentCounter=$sentCounter")
            val elapsed = SystemClock.elapsedRealtime() - tStart

            sentCounter++
            if (SAVE_SENT_IMAGES) {
                saveSentPng(pngBytes, currentSeq, cnnResult.maxProb)
            }
            rectifiedBgr.release()

            synchronized(frameLock) {
                latestRectifiedPng = pngBytes
                latestRectifiedSeq = currentSeq
                latestPreviewJpeg = jpegBytes
                latestCorners = copiedCorners
                latestInferenceMs = elapsed
                latestFrameTimestampMs = tStart
            }
            bulletinBoard.publish(
                CornerBulletinBoard.Snapshot(
                    seq = currentSeq,
                    timestampMs = tStart,
                    corners = copiedCorners,
                    rectifiedPng = pngBytes,
                    previewJpeg = jpegBytes,
                    inferenceMs = elapsed,
                    sourceModel = "YOLO",
                    interferenceBlocked = false,
                    cnnMaxProb = cnnResult.maxProb,
                    yoloCompareSummary = "YOLO_CLONE(seq=${entry.seq})"
                )
            )
        } finally {
            bgrFull.release()
        }
    }

    private fun bitmapToBgrMat(bitmap: Bitmap): Mat {
        val rgbaFull = Mat()
        Utils.bitmapToMat(bitmap, rgbaFull)
        val bgrFull = Mat()
        when (rgbaFull.channels()) {
            4 -> Imgproc.cvtColor(rgbaFull, bgrFull, Imgproc.COLOR_RGBA2BGR)
            3 -> rgbaFull.copyTo(bgrFull)
            else -> Imgproc.cvtColor(rgbaFull, bgrFull, Imgproc.COLOR_GRAY2BGR)
        }
        rgbaFull.release()
        return bgrFull
    }

    private fun saveSentPng(pngBytes: ByteArray, seq: Long, maxProb: Float) {
        try {
            val dir = getOrCreateSessionSentDir()
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.JAPAN).format(Date())
            val probTag = "%.3f".format(Locale.US, maxProb)
            val outFile = File(dir, "sent_${stamp}_seq${seq}_p${probTag}.png")
            FileOutputStream(outFile).use { it.write(pngBytes) }
        } catch (e: Exception) {
            Log.e(TAG, "合格画像保存エラー", e)
        }
    }

    private fun saveBlockedJpg(
        srcBgr: Mat,
        seq: Long,
        leftProb: Float,
        rightProb: Float,
        maxProb: Float,
        hitEdge: String,
        reason: String
    ) {
        try {
            val dir = getOrCreateSessionBlockedDir()
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.JAPAN).format(Date())
            val lTag = "%.3f".format(Locale.US, leftProb)
            val rTag = "%.3f".format(Locale.US, rightProb)
            val mTag = "%.3f".format(Locale.US, maxProb)
            val outFile = File(dir, "blocked_${stamp}_seq${seq}_${hitEdge}_M${mTag}_L${lTag}_R${rTag}_${reason}.jpg")
            val mob = MatOfByte()
            val params = org.opencv.core.MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 80)
            Imgcodecs.imencode(".jpg", srcBgr, mob, params)
            FileOutputStream(outFile).use { it.write(mob.toArray()) }
            params.release()
            mob.release()
        } catch (e: Exception) {
            Log.e(TAG, "不合格画像保存エラー", e)
        }
    }

    private fun validateAndStabilizeCorners(
        rawCorners: List<Point>?,
        srcWidth: Int,
        srcHeight: Int,
        nowMs: Long
    ): List<Point>? {
        if (rawCorners == null || rawCorners.size != 4) {
            return fallbackToRecentCorners(nowMs)
        }
        val ordered = orderQuadClockwise(rawCorners) ?: return fallbackToRecentCorners(nowMs)
        for (p in ordered) {
            if (p.x.isNaN() || p.y.isNaN() || p.x.isInfinite() || p.y.isInfinite()) {
                return fallbackToRecentCorners(nowMs)
            }
        }
        val area = polygonArea(ordered)
        val frameArea = max(1, srcWidth * srcHeight).toDouble()
        if (area < frameArea * MIN_QUAD_AREA_RATIO || area > frameArea * MAX_QUAD_AREA_RATIO) {
            return fallbackToRecentCorners(nowMs)
        }
        for (i in 0 until 4) {
            val p0 = ordered[i]
            val p1 = ordered[(i + 1) % 4]
            if (hypot(p1.x - p0.x, p1.y - p0.y) < MIN_QUAD_SIDE_PX) {
                return fallbackToRecentCorners(nowMs)
            }
        }
        val prev = lastValidCorners
        if (prev != null && prev.size == 4 && (nowMs - lastValidTimestampMs) <= 1500L) {
            var maxStep = 0.0
            for (i in 0 until 4) {
                val d = hypot(ordered[i].x - prev[i].x, ordered[i].y - prev[i].y)
                if (d > maxStep) maxStep = d
            }
            if (maxStep > MAX_CORNER_STEP_PX) {
                return fallbackToRecentCorners(nowMs)
            }
        }
        lastValidCorners = ordered.map { Point(it.x, it.y) }
        lastValidTimestampMs = nowMs
        return ordered
    }

    private fun fallbackToRecentCorners(nowMs: Long): List<Point>? {
        val prev = lastValidCorners ?: return null
        return if ((nowMs - lastValidTimestampMs) <= CORNER_STALE_MS) prev.map { Point(it.x, it.y) } else null
    }

    private fun orderQuadClockwise(pts: List<Point>): List<Point>? {
        if (pts.size != 4) return null
        val cx = pts.map { it.x }.average()
        val cy = pts.map { it.y }.average()
        val sorted = pts.sortedBy { kotlin.math.atan2(it.y - cy, it.x - cx) }
        var topLeftIdx = 0
        var bestScore = Double.POSITIVE_INFINITY
        for (i in sorted.indices) {
            val s = sorted[i].x + sorted[i].y
            if (s < bestScore) {
                bestScore = s
                topLeftIdx = i
            }
        }
        val ordered = List(4) { idx -> sorted[(topLeftIdx + idx) % 4] }
        return if (polygonArea(ordered) < 1.0) null else ordered
    }

    private fun polygonArea(pts: List<Point>): Double {
        var sum = 0.0
        for (i in pts.indices) {
            val p0 = pts[i]
            val p1 = pts[(i + 1) % pts.size]
            sum += p0.x * p1.y - p1.x * p0.y
        }
        return abs(sum) * 0.5
    }

    private fun warpBoard(srcBgr: Mat, corners: List<Point>, outSize: Int): Mat {
        val srcMat = MatOfPoint2f(corners[0], corners[1], corners[2], corners[3])
        val dstMat = MatOfPoint2f(
            Point(0.0, 0.0),
            Point((outSize - 1).toDouble(), 0.0),
            Point((outSize - 1).toDouble(), (outSize - 1).toDouble()),
            Point(0.0, (outSize - 1).toDouble())
        )
        val transform = Imgproc.getPerspectiveTransform(srcMat, dstMat)
        val dst = Mat(outSize, outSize, CvType.CV_8UC3)
        Imgproc.warpPerspective(srcBgr, dst, transform, Size(outSize.toDouble(), outSize.toDouble()))
        srcMat.release()
        dstMat.release()
        transform.release()
        return dst
    }

    private fun buildPreviewJpeg(srcBgr: Mat, corners: List<Point>): ByteArray {
        val drawMat = Mat()
        srcBgr.copyTo(drawMat)
        if (drawMat.cols() != previewWidth || drawMat.rows() != previewHeight) {
            Imgproc.resize(drawMat, drawMat, Size(previewWidth.toDouble(), previewHeight.toDouble()))
        }
        val sx = drawMat.cols().toDouble() / max(1, srcBgr.cols())
        val sy = drawMat.rows().toDouble() / max(1, srcBgr.rows())
        for (i in 0 until 4) {
            val p0 = Point(corners[i].x * sx, corners[i].y * sy)
            val p1 = Point(corners[(i + 1) % 4].x * sx, corners[(i + 1) % 4].y * sy)
            Imgproc.line(drawMat, p0, p1, org.opencv.core.Scalar(0.0, 255.0, 0.0), 2)
        }
        val mob = MatOfByte()
        Imgcodecs.imencode(".jpg", drawMat, mob)
        val bytes = mob.toArray()
        mob.release()
        drawMat.release()
        return bytes
    }

    private fun encodePng(mat: Mat): ByteArray {
        val mob = MatOfByte()
        Imgcodecs.imencode(".png", mat, mob)
        val bytes = mob.toArray()
        mob.release()
        return bytes
    }

    private fun saveRejectedFrame(srcBgr: Mat, rawCorners: List<Point>?, seq: Long) {
        if (!DebugConfig.DEBUG_SAVE_REJECTED) return
        try {
            val dir = getOrCreateSessionRejectedDir()
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.JAPAN).format(Date())
            val outFile = File(dir, "rejected_${stamp}_seq$seq.jpg")
            val mob = MatOfByte()
            val params = org.opencv.core.MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 75)
            Imgcodecs.imencode(".jpg", srcBgr, mob, params)
            FileOutputStream(outFile).use { it.write(mob.toArray()) }
            params.release()
            mob.release()
        } catch (e: Exception) {
            Log.e(TAG, "Rejected画像保存エラー", e)
        }
    }

    fun getLatestBulletinSnapshot(): CornerBulletinBoard.Snapshot = bulletinBoard.read()
    fun getLatestRectifiedPng(): ByteArray? = synchronized(frameLock) { latestRectifiedPng }
    fun getLatestRectifiedSeq(): Long = synchronized(frameLock) { latestRectifiedSeq }
    fun getLatestPreviewJpeg(): ByteArray? = synchronized(frameLock) { latestPreviewJpeg }
    fun getLatestCorners(): List<Point>? = synchronized(frameLock) { latestCorners }
    fun getLatestInferenceMs(): Long = synchronized(frameLock) { latestInferenceMs }
    fun getLatestFrameTimestampMs(): Long = synchronized(frameLock) { latestFrameTimestampMs }
    fun getYolo2RatioDenominator(): Double? = synchronized(calibrationLock) { yolo2RatioDenominator }

    fun release() {
        isReleased.set(true)
        synchronized(yoloLock) {
            pendingYoloTask?.bitmap?.let { if (!it.isRecycled) it.recycle() }
            pendingYoloTask = null
        }
        synchronized(pipelineLock) {
            pendingPipelineTask?.bitmap?.let { if (!it.isRecycled) it.recycle() }
            pendingPipelineTask = null
        }
        yoloExecutor.shutdownNow()
        calibrationExecutor.shutdownNow()
        pipelineExecutor.shutdownNow()
        onAbortOrReset()
        interferenceCnnDetector.close()
        cornerInterpreter?.close()
        synchronized(frameLock) {
            latestRectifiedPng = null
            latestRectifiedSeq = 0L
            latestPreviewJpeg = null
            latestCorners = null
        }
        Core.setNumThreads(1)
    }
}
