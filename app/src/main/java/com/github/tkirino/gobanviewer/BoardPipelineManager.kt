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
        private const val MIN_QUAD_AREA_RATIO = 0.08
        private const val MAX_QUAD_AREA_RATIO = 0.96
        private const val MIN_QUAD_SIDE_PX = 80.0
        private const val MAX_CORNER_STEP_PX = 180.0
        private const val GRID_SPAN_UNITS = 19.5
        private const val WOOD_BAND_UNITS = 0.5
        private const val CNN_THRESHOLD = 0.3f
        private const val SAVE_SENT_IMAGES = false
        private const val SAVE_BLOCKED_IMAGES = false
    }

    private val appContext = context.applicationContext
    private val cornerInterpreter: Interpreter? = createCornerInterpreter(appContext)
    private val cornerDetector: YoloCornerDetector? = cornerInterpreter?.let { YoloCornerDetector(it) }
    private val interferenceCnnDetector = InterferenceCnnDetector(
        context = appContext,
        assetName = "detect_interference_float32.tflite",
        threshold = CNN_THRESHOLD
    )

    // 罫線外枠から約25.6px（rectifiedSize=1000で1000/19.5*0.5）の木部帯を対象とする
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

    private var frameCounter: Long = 0L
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
                if (!dir.exists()) {
                    dir.mkdirs()
                }
                Log.d(TAG, "Rejected画像セッション保存先: ${dir.absolutePath}")
            }
            if (SAVE_SENT_IMAGES) {
                val sentDir = getSessionSentDirLocked()
                if (!sentDir.exists()) {
                    sentDir.mkdirs()
                }
                Log.d(TAG, "合格(送信候補)画像セッション保存先: ${sentDir.absolutePath}")
            }
            if (SAVE_BLOCKED_IMAGES) {
                val blockedDir = getSessionBlockedDirLocked()
                if (!blockedDir.exists()) {
                    blockedDir.mkdirs()
                }
                Log.d(TAG, "不合格(ブロック)画像セッション保存先: ${blockedDir.absolutePath}")
            }
            return if (DebugConfig.DEBUG_SAVE_REJECTED) getSessionRejectedDirLocked() else null
        }
    }

    private fun getSessionRejectedDirLocked(): File {
        val downloadDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        return File(File(downloadDir, "GobanViewer_Rejected"), currentSessionFolderName)
    }

    private fun getSessionSentDirLocked(): File {
        val downloadDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        return File(File(downloadDir, "GobanViewer_Sent"), currentSessionFolderName)
    }

    private fun getSessionBlockedDirLocked(): File {
        val downloadDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        return File(File(downloadDir, "GobanViewer_Blocked"), currentSessionFolderName)
    }

    private fun getOrCreateSessionRejectedDir(): File {
        synchronized(sessionLock) {
            val dir = getSessionRejectedDirLocked()
            if (!dir.exists()) {
                dir.mkdirs()
            }
            return dir
        }
    }

    private fun getOrCreateSessionSentDir(): File {
        synchronized(sessionLock) {
            val dir = getSessionSentDirLocked()
            if (!dir.exists()) {
                dir.mkdirs()
            }
            return dir
        }
    }

    private fun getOrCreateSessionBlockedDir(): File {
        synchronized(sessionLock) {
            val dir = getSessionBlockedDirLocked()
            if (!dir.exists()) {
                dir.mkdirs()
            }
            return dir
        }
    }

    private fun createCornerInterpreter(ctx: Context): Interpreter? {
        val modelAssetName = "board_corner_model.tflite"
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
        interferenceProbe.onReadyPressed()
    }

    fun onAbortOrReset() {
        syncDebugSaveFlags()
        interferenceProbe.onAbortOrReset()
    }

    private fun syncDebugSaveFlags() {
        try {
            val field = BorderInterferenceProbe::class.java.getDeclaredField("saveInterferenceImage")
            field.isAccessible = true
            field.setBoolean(interferenceProbe, DebugConfig.DEBUG_SAVE_INTERFERENCE)
        } catch (_: Exception) {
            // BorderInterferenceProbe 側のプロパティ仕様が異なる場合は安全にスキップ
        }
    }

    fun processBitmap(bitmap: Bitmap) {
        val tStart = SystemClock.elapsedRealtime()
        frameCounter++
        val currentSeq = frameCounter

        val rgbaFull = Mat()
        Utils.bitmapToMat(bitmap, rgbaFull)

        val bgrFull = Mat()
        when (rgbaFull.channels()) {
            4 -> Imgproc.cvtColor(rgbaFull, bgrFull, Imgproc.COLOR_RGBA2BGR)
            3 -> rgbaFull.copyTo(bgrFull)
            else -> Imgproc.cvtColor(rgbaFull, bgrFull, Imgproc.COLOR_GRAY2BGR)
        }
        rgbaFull.release()

        try {
            val guideRect = Rect(0, 0, bgrFull.cols(), bgrFull.rows())
            val detection = cornerDetector?.detectCorners(bgrFull, guideRect)
            val rawCorners = detection?.corners

            val validatedCorners = validateAndStabilizeCorners(
                rawCorners = rawCorners,
                srcWidth = bgrFull.cols(),
                srcHeight = bgrFull.rows(),
                nowMs = tStart
            )
            if (validatedCorners == null) {
                rejectedCounter++
                synchronized(frameLock) {
                    latestCorners = null
                }
                if (DebugConfig.DEBUG_SAVE_REJECTED) {
                    saveRejectedFrame(bgrFull, rawCorners, currentSeq)
                }
                if (tStart - lastRejectedLogMs >= 1000L) {
                    lastRejectedLogMs = tStart
                    Log.w(
                        TAG,
                        "不正検出のため破棄: seq=$currentSeq, rejectedTotal=$rejectedCounter, rawCorners=${rawCorners?.size ?: 0}"
                    )
                }
                return
            }

            val rectifiedBgr = warpBoard(bgrFull, validatedCorners, rectifiedSize)
            if (rectifiedBgr.empty()) {
                rectifiedBgr.release()
                return
            }

            // 比較観測用に probe は回すが、送信ゲートは CNN 単体とする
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
                        "INTERFERENCE抑止(CNN): seq=$currentSeq, total=$interferenceCounter, probeShadow=$isProbeInterference, edge=${cnnResult.hitEdge}, max=${"%.3f".format(cnnResult.maxProb)} (BOT_L=${"%.3f".format(cnnResult.leftProb)}, BOT_R=${"%.3f".format(cnnResult.rightProb)}), reason=${cnnResult.reason}"
                    )
                }
                return
            }

            val pngBytes = encodePng(rectifiedBgr)
            val jpegBytes = buildPreviewJpeg(bgrFull, validatedCorners)
            val elapsed = SystemClock.elapsedRealtime() - tStart

            sentCounter++
            if (SAVE_SENT_IMAGES) {
                saveSentPng(pngBytes, currentSeq, cnnResult.maxProb)
            }
            Log.d(
                TAG,
                "SENT候補更新: seq=$currentSeq, sentTotal=$sentCounter, probeShadow=$isProbeInterference, cnnMax=${"%.3f".format(cnnResult.maxProb)} (L=${"%.3f".format(cnnResult.leftProb)}, R=${"%.3f".format(cnnResult.rightProb)}), elapsed=${elapsed}ms"
            )

            rectifiedBgr.release()

            synchronized(frameLock) {
                latestRectifiedPng = pngBytes
                latestRectifiedSeq = currentSeq
                latestPreviewJpeg = jpegBytes
                latestCorners = validatedCorners.map { Point(it.x, it.y) }
                latestInferenceMs = elapsed
                latestFrameTimestampMs = tStart
            }
        } finally {
            bgrFull.release()
        }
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
        val minArea = frameArea * MIN_QUAD_AREA_RATIO
        val maxArea = frameArea * MAX_QUAD_AREA_RATIO
        if (area < minArea || area > maxArea) {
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
        if ((nowMs - lastValidTimestampMs) <= 800L) {
            return prev.map { Point(it.x, it.y) }
        }
        return null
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
        if (polygonArea(ordered) < 1.0) return null
        return ordered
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

    fun getLatestRectifiedPng(): ByteArray? = synchronized(frameLock) { latestRectifiedPng }
    fun getLatestRectifiedSeq(): Long = synchronized(frameLock) { latestRectifiedSeq }
    fun getLatestPreviewJpeg(): ByteArray? = synchronized(frameLock) { latestPreviewJpeg }
    fun getLatestCorners(): List<Point>? = synchronized(frameLock) { latestCorners }
    fun getLatestInferenceMs(): Long = synchronized(frameLock) { latestInferenceMs }
    fun getLatestFrameTimestampMs(): Long = synchronized(frameLock) { latestFrameTimestampMs }

    fun release() {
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
