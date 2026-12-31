import android.os.Environment
import android.os.SystemClock
import android.util.Log
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class BorderInterferenceProbe(
    private val borderThickness: Int = 26,
    private val segmentsPerSide: Int = 10,
    private val skipFramesAfterReady: Int = 2,
    private val warmupFrames: Int = 3,
    private val moveThresholdPx: Double = 8.0,
    private val segDistSqThreshold: Double = 3500.0,
    private val minChangedSegments: Int = 3,
    private val singleChangeConfirmFrames: Int = 2,
    private val saveInterferenceImage: Boolean = false,
    private val saveBottomSpacetime: Boolean = false,
    private val saveInterferenceCsv: Boolean = false
) {
    companion object {
        private const val TAG = "BorderInterferenceProbe"
        private const val GRID_SPAN_UNITS = 19.5
        private const val WOOD_BAND_UNITS = 0.5
        private const val OUTER_MARGIN_UNITS = 0.75
    }

    private val lock = Any()
    private var armed: Boolean = false
    private var framesSinceReady: Int = 0

    private val warmupQuads = mutableListOf<List<Point>>()
    private val warmupVecs = mutableListOf<DoubleArray>()

    private var refQuad: List<Point>? = null
    private var refCentroid: Pair<Double, Double>? = null
    private var refVec: DoubleArray? = null

    private var lastSingleSegIndex: Int = -1
    private var singleSegStreak: Int = 0

    private var frameSeq: Long = 0
    private var lastObservedSourceSeq: Long = -1L
    private var lastObservedFrameMs: Long = -1L

    private var currentSessionFolderName: String = createSessionFolderName()
    private var logDir: File? = null
    private var csvFile: File? = null
    private var headerWritten: Boolean = false

    // 下端帯（生 / 初期基準との差 / 直前との差）の時空図蓄積用
    private var refBottomBand: Mat? = null
    private var prevBottomBand: Mat? = null
    private val spacetimeRowMats = mutableListOf<Mat>()
    private var spacetimeSavedForSession: Boolean = false

    private fun createSessionFolderName(): String {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.JAPAN).format(Date())
        return "session_$stamp"
    }

    private fun clearSpacetimeBuffersLocked() {
        refBottomBand?.release()
        refBottomBand = null
        prevBottomBand?.release()
        prevBottomBand = null
        for (m in spacetimeRowMats) {
            m.release()
        }
        spacetimeRowMats.clear()
        spacetimeSavedForSession = false
    }

    private fun startNewSessionLocked() {
        clearSpacetimeBuffersLocked()
        currentSessionFolderName = createSessionFolderName()
        logDir = null
        csvFile = null
        headerWritten = false
        if (saveInterferenceCsv || saveInterferenceImage || saveBottomSpacetime) {
            ensureLogDirLocked(createCsv = saveInterferenceCsv)
        }
    }

    fun onReadyPressed() {
        synchronized(lock) {
            armed = true
            framesSinceReady = 0
            lastObservedSourceSeq = -1L
            lastObservedFrameMs = -1L
            lastSingleSegIndex = -1
            singleSegStreak = 0
            warmupQuads.clear()
            warmupVecs.clear()
            refQuad = null
            refCentroid = null
            refVec = null
            startNewSessionLocked()
            Log.d(
                TAG,
                "READY基準リセット(木部帯): borderThickness=$borderThickness, skip=$skipFramesAfterReady, warmup=$warmupFrames, segThrSq=$segDistSqThreshold, minSegs=$minChangedSegments, singleStreak=$singleChangeConfirmFrames, saveImg=$saveInterferenceImage, spacetime=$saveBottomSpacetime, saveCsv=$saveInterferenceCsv, log=${csvFile?.absolutePath}"
            )
        }
    }

    fun onAbortOrReset() {
        synchronized(lock) {
            flushBottomSpacetimeLocked()
            armed = false
            framesSinceReady = 0
            lastObservedSourceSeq = -1L
            lastObservedFrameMs = -1L
            lastSingleSegIndex = -1
            singleSegStreak = 0
            warmupQuads.clear()
            warmupVecs.clear()
            refQuad = null
            refCentroid = null
            refVec = null
        }
    }

    private fun ensureLogDirLocked(createCsv: Boolean = saveInterferenceCsv) {
        if (logDir == null) {
            try {
                val downloadDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                val dir = File(File(downloadDir, "GobanViewer_Interference"), currentSessionFolderName)
                if (!dir.exists()) {
                    dir.mkdirs()
                }
                logDir = dir
            } catch (e: Exception) {
                Log.e(TAG, "ログディレクトリ初期化エラー", e)
                return
            }
        }
        if (!createCsv || csvFile != null) return
        try {
            val dir = logDir ?: return
            val file = File(dir, "interference_log.csv")
            csvFile = file
            if (!headerWritten) {
                FileWriter(file, true).use { fw ->
                    fw.append(
                        "seq,source_seq,frame_ms,elapsed_ms,armed,status,rebaselined,centroid_shift_px,max_corner_shift_px,changed_segments,max_seg_dist_sq,total_dist_sq\n"
                    )
                }
                headerWritten = true
            }
        } catch (e: Exception) {
            Log.e(TAG, "CSV初期化エラー", e)
        }
    }

    private fun extractBottomWoodBand(rectifiedMat: Mat): Mat? {
        val h = rectifiedMat.rows()
        val w = rectifiedMat.cols()
        if (rectifiedMat.empty() || h <= 0 || w <= 0 || rectifiedMat.channels() < 3) return null

        val (xBandStart, xBandEnd) = computeWoodBandRange(w)
        val (yBandStart, yBandEnd) = computeWoodBandRange(h)

        val x0 = max(0, min(w - 1, xBandEnd))
        val x1 = max(x0 + 1, min(w, w - xBandEnd))
        val y1 = max(1, min(h, h - yBandStart))
        val y0 = max(0, min(y1 - 1, h - yBandEnd))
        if (x1 <= x0 || y1 <= y0) return null

        val bgrMat = Mat()
        when (rectifiedMat.channels()) {
            4 -> Imgproc.cvtColor(rectifiedMat, bgrMat, Imgproc.COLOR_RGBA2BGR)
            1 -> Imgproc.cvtColor(rectifiedMat, bgrMat, Imgproc.COLOR_GRAY2BGR)
            else -> rectifiedMat.copyTo(bgrMat)
        }
        val band = bgrMat.submat(y0, y1, x0, x1).clone()
        bgrMat.release()
        return band
    }

    private fun makeSignedDiffMat(currBgr: Mat, baseBgr: Mat, gain: Double): Mat {
        val curr16 = Mat()
        val base16 = Mat()
        currBgr.convertTo(curr16, CvType.CV_16SC3)
        baseBgr.convertTo(base16, CvType.CV_16SC3)

        val diff16 = Mat()
        Core.subtract(curr16, base16, diff16)
        Core.convertScaleAbs(diff16, diff16, gain, 128.0)

        curr16.release()
        base16.release()
        return diff16
    }

    private fun recordBottomSpacetimeRowLocked(rectifiedMat: Mat, seq: Long) {
        if (!saveBottomSpacetime || spacetimeSavedForSession) return
        val band = extractBottomWoodBand(rectifiedMat) ?: return

        if (refBottomBand == null) {
            refBottomBand = band.clone()
        }
        if (prevBottomBand == null) {
            prevBottomBand = band.clone()
        }

        val diffRef = makeSignedDiffMat(band, refBottomBand!!, 2.0)
        val diffPrev = makeSignedDiffMat(band, prevBottomBand!!, 3.0)

        val sepWidth = 6
        val sep = Mat(band.rows(), sepWidth, CvType.CV_8UC3, Scalar(210.0, 210.0, 210.0))

        val row = Mat()
        Core.hconcat(listOf(band, sep, diffRef, sep, diffPrev), row)

        Imgproc.putText(
            row,
            seq.toString(),
            Point(2.0, max(10.0, band.rows() - 4.0)),
            Imgproc.FONT_HERSHEY_SIMPLEX,
            0.35,
            Scalar(0.0, 255.0, 255.0),
            1,
            Imgproc.LINE_AA
        )

        spacetimeRowMats.add(row)

        prevBottomBand?.release()
        prevBottomBand = band.clone()

        band.release()
        sep.release()
        diffRef.release()
        diffPrev.release()
    }

    private fun flushBottomSpacetimeLocked() {
        if (!saveBottomSpacetime || spacetimeSavedForSession || spacetimeRowMats.isEmpty()) {
            clearSpacetimeBuffersLocked()
            return
        }
        ensureLogDirLocked(createCsv = false)
        val dir = logDir
        if (dir != null) {
            val outMat = Mat()
            try {
                Core.vconcat(spacetimeRowMats, outMat)
                val outFile = File(dir, "bottom_spacetime.png")
                Imgcodecs.imwrite(outFile.absolutePath, outMat)
                spacetimeSavedForSession = true
                Log.d(
                    TAG,
                    "下端時空図を保存しました: ${outFile.absolutePath} (${outMat.cols()}x${outMat.rows()}, rows=${spacetimeRowMats.size})"
                )
            } catch (e: Exception) {
                Log.e(TAG, "下端時空図の保存エラー", e)
            } finally {
                outMat.release()
            }
        }
        clearSpacetimeBuffersLocked()
    }

    private fun saveInterferenceMatLocked(mat: Mat, seq: Long, frameMs: Long) {
        if (!saveInterferenceImage || mat.empty()) return
        ensureLogDirLocked(createCsv = false)
        val dir = logDir ?: return
        try {
            val encodeMat = Mat()
            when (mat.channels()) {
                4 -> Imgproc.cvtColor(mat, encodeMat, Imgproc.COLOR_RGBA2BGR)
                1 -> Imgproc.cvtColor(mat, encodeMat, Imgproc.COLOR_GRAY2BGR)
                else -> mat.copyTo(encodeMat)
            }
            val mob = MatOfByte()
            Imgcodecs.imencode(".jpg", encodeMat, mob)
            val bytes = mob.toArray()
            mob.release()
            encodeMat.release()

            val timeStamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.JAPAN).format(Date())
            val outFile = File(dir, "interference_${timeStamp}_seq${seq}_t${frameMs}.jpg")
            FileOutputStream(outFile).use { fos ->
                fos.write(bytes)
            }
        } catch (e: Exception) {
            Log.e(TAG, "INTERFERENCE画像保存エラー (seq=$seq)", e)
        }
    }

    private fun appendCsvLocked(
        seq: Long,
        sourceSeq: Long,
        frameMs: Long,
        elapsedMs: Long,
        isArmed: Boolean,
        status: String,
        rebaselined: Boolean,
        centroidShift: Double,
        maxCornerShift: Double,
        changedSegments: Int,
        maxSegDistSq: Double,
        totalDistSq: Double
    ) {
        if (!saveInterferenceCsv) return
        ensureLogDirLocked(createCsv = true)
        val file = csvFile ?: return
        try {
            FileWriter(file, true).use { fw ->
                fw.append(
                    String.format(
                        Locale.US,
                        "%d,%d,%d,%d,%s,%s,%s,%.3f,%.3f,%d,%.2f,%.2f\n",
                        seq,
                        sourceSeq,
                        frameMs,
                        elapsedMs,
                        isArmed,
                        status,
                        rebaselined,
                        centroidShift,
                        maxCornerShift,
                        changedSegments,
                        maxSegDistSq,
                        totalDistSq
                    )
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "CSV追記エラー", e)
        }
    }

    private fun centroidOf(quad: List<Point>): Pair<Double, Double> {
        var sx = 0.0
        var sy = 0.0
        for (p in quad) {
            sx += p.x
            sy += p.y
        }
        val n = max(1, quad.size)
        return Pair(sx / n, sy / n)
    }

    private fun medianOfSorted(values: DoubleArray): Double {
        if (values.isEmpty()) return 0.0
        values.sort()
        val mid = values.size / 2
        return if (values.size % 2 == 1) {
            values[mid]
        } else {
            0.5 * (values[mid - 1] + values[mid])
        }
    }

    private fun computeWoodBandRange(size: Int): Pair<Int, Int> {
        val gridStep = size.toDouble() / GRID_SPAN_UNITS
        val outerMarginPx = (gridStep * OUTER_MARGIN_UNITS).roundToInt()
        val bandWidthPx = max(
            4,
            min(
                borderThickness,
                (gridStep * WOOD_BAND_UNITS).roundToInt()
            )
        )
        val startOffset = max(0, outerMarginPx - bandWidthPx)
        val endOffset = min(size / 3, max(startOffset + 4, outerMarginPx))
        return Pair(startOffset, endOffset)
    }

    fun extractBorderMedianVector(rectifiedMat: Mat): DoubleArray {
        val h = rectifiedMat.rows()
        val w = rectifiedMat.cols()
        val ch = rectifiedMat.channels()
        if (rectifiedMat.empty() || h <= 0 || w <= 0 || ch < 3) {
            return DoubleArray(0)
        }

        val (xBandStart, xBandEnd) = computeWoodBandRange(w)
        val (yBandStart, yBandEnd) = computeWoodBandRange(h)
        val n = max(1, segmentsPerSide)

        val strips = listOf(
            intArrayOf(xBandEnd, yBandStart, max(xBandEnd + 1, w - xBandEnd), yBandEnd),
            intArrayOf(xBandEnd, max(yBandEnd + 1, h - yBandEnd), max(xBandEnd + 1, w - xBandEnd), h - yBandStart),
            intArrayOf(xBandStart, yBandEnd, xBandEnd, max(yBandEnd + 1, h - yBandEnd)),
            intArrayOf(max(xBandEnd + 1, w - xBandEnd), yBandEnd, w - xBandStart, max(yBandEnd + 1, h - yBandEnd))
        )

        val buf = ByteArray(ch)
        val outList = ArrayList<Double>(strips.size * n * 3)

        for (s in strips) {
            val sx0 = max(0, min(w, s[0]))
            val sy0 = max(0, min(h, s[1]))
            val sx1 = max(sx0, min(w, s[2]))
            val sy1 = max(sy0, min(h, s[3]))
            val sw = sx1 - sx0
            val sh = sy1 - sy0
            if (sw <= 0 || sh <= 0) continue

            val horizontalSplit = sw >= sh
            for (seg in 0 until n) {
                val xStart: Int
                val xEnd: Int
                val yStart: Int
                val yEnd: Int
                if (horizontalSplit) {
                    xStart = sx0 + (sw * seg) / n
                    xEnd = sx0 + (sw * (seg + 1)) / n
                    yStart = sy0
                    yEnd = sy1
                } else {
                    xStart = sx0
                    xEnd = sx1
                    yStart = sy0 + (sh * seg) / n
                    yEnd = sy0 + (sh * (seg + 1)) / n
                }
                if (xEnd <= xStart || yEnd <= yStart) continue

                val pixelCount = (xEnd - xStart) * (yEnd - yStart)
                val rArr = DoubleArray(pixelCount)
                val gArr = DoubleArray(pixelCount)
                val bArr = DoubleArray(pixelCount)
                var idx = 0

                for (y in yStart until yEnd) {
                    for (x in xStart until xEnd) {
                        rectifiedMat.get(y, x, buf)
                        val bVal = (buf[0].toInt() and 0xFF).toDouble()
                        val gVal = (buf[1].toInt() and 0xFF).toDouble()
                        val rVal = (buf[2].toInt() and 0xFF).toDouble()
                        rArr[idx] = rVal
                        gArr[idx] = gVal
                        bArr[idx] = bVal
                        idx++
                    }
                }

                if (idx > 0) {
                    val rSub = rArr.copyOf(idx)
                    val gSub = gArr.copyOf(idx)
                    val bSub = bArr.copyOf(idx)
                    outList.add(medianOfSorted(rSub))
                    outList.add(medianOfSorted(gSub))
                    outList.add(medianOfSorted(bSub))
                }
            }
        }

        return outList.toDoubleArray()
    }

    fun observe(
        rectifiedMat: Mat,
        corners: List<Point>?,
        sourceSeq: Long = -1L,
        frameTimestampMs: Long = -1L
    ): Boolean {
        if (rectifiedMat.empty() || corners == null || corners.size != 4) return false

        val nowMs = SystemClock.elapsedRealtime()
        val effectiveFrameMs = if (frameTimestampMs >= 0L) frameTimestampMs else nowMs

        synchronized(lock) {
            if (!armed) {
                return false
            }

            val isDuplicateFrame =
                (sourceSeq >= 0L && sourceSeq == lastObservedSourceSeq) ||
                        (sourceSeq < 0L && frameTimestampMs >= 0L && frameTimestampMs == lastObservedFrameMs)
            if (isDuplicateFrame) {
                return false
            }

            if (sourceSeq >= 0L) {
                lastObservedSourceSeq = sourceSeq
            }
            if (frameTimestampMs >= 0L) {
                lastObservedFrameMs = frameTimestampMs
            }

            frameSeq++
            val currentSeq = frameSeq

            val vec = extractBorderMedianVector(rectifiedMat)
            if (vec.isEmpty()) return false

            recordBottomSpacetimeRowLocked(rectifiedMat, currentSeq)

            framesSinceReady++
            if (framesSinceReady <= skipFramesAfterReady) {
                appendCsvLocked(
                    currentSeq, sourceSeq, effectiveFrameMs, nowMs,
                    true, "SKIP_SETTLE", false, 0.0, 0.0, 0, 0.0, 0.0
                )
                return false
            }

            if (refVec == null || refQuad == null || refCentroid == null) {
                warmupQuads.add(corners.map { Point(it.x, it.y) })
                warmupVecs.add(vec)
                if (warmupQuads.size >= max(1, warmupFrames)) {
                    val avgQuad = (0 until 4).map { i ->
                        val mx = warmupQuads.map { it[i].x }.average()
                        val my = warmupQuads.map { it[i].y }.average()
                        Point(mx, my)
                    }
                    val avgVec = DoubleArray(vec.size) { d ->
                        warmupVecs.map { it[d] }.average()
                    }
                    refQuad = avgQuad
                    refCentroid = centroidOf(avgQuad)
                    refVec = avgVec
                    lastSingleSegIndex = -1
                    singleSegStreak = 0
                    Log.d(TAG, "基準確定: samples=${warmupQuads.size}, vecLen=${avgVec.size}")
                    appendCsvLocked(
                        currentSeq, sourceSeq, effectiveFrameMs, nowMs,
                        true, "REF_SET", true, 0.0, 0.0, 0, 0.0, 0.0
                    )
                } else {
                    appendCsvLocked(
                        currentSeq, sourceSeq, effectiveFrameMs, nowMs,
                        true, "WARMUP", false, 0.0, 0.0, 0, 0.0, 0.0
                    )
                }
                return false
            }

            val rQuad = refQuad!!
            val rCent = refCentroid!!
            val rVec = refVec!!

            val currCent = centroidOf(corners)
            val centroidShift = hypot(currCent.first - rCent.first, currCent.second - rCent.second)

            var maxCornerShift = 0.0
            for (i in 0 until 4) {
                val d = hypot(corners[i].x - rQuad[i].x, corners[i].y - rQuad[i].y)
                if (d > maxCornerShift) maxCornerShift = d
            }

            if (centroidShift > moveThresholdPx || maxCornerShift > moveThresholdPx) {
                refQuad = corners.map { Point(it.x, it.y) }
                refCentroid = currCent
                refVec = vec.copyOf()
                lastSingleSegIndex = -1
                singleSegStreak = 0
                Log.d(
                    TAG,
                    String.format(
                        Locale.US,
                        "REBASELINED: cShift=%.2fpx, maxCorner=%.2fpx",
                        centroidShift,
                        maxCornerShift
                    )
                )
                appendCsvLocked(
                    currentSeq, sourceSeq, effectiveFrameMs, nowMs,
                    true, "REBASELINED", true, centroidShift, maxCornerShift, 0, 0.0, 0.0
                )
                return false
            }

            val numSegments = min(vec.size, rVec.size) / 3
            var changedSegments = 0
            var lastChangedSegIdx = -1
            var maxSegDistSq = 0.0
            var totalDistSq = 0.0

            for (s in 0 until numSegments) {
                val baseIdx = s * 3
                val dr = vec[baseIdx] - rVec[baseIdx]
                val dg = vec[baseIdx + 1] - rVec[baseIdx + 1]
                val db = vec[baseIdx + 2] - rVec[baseIdx + 2]
                val segDistSq = dr * dr + dg * dg + db * db

                totalDistSq += segDistSq
                if (segDistSq > maxSegDistSq) {
                    maxSegDistSq = segDistSq
                }
                if (segDistSq > segDistSqThreshold) {
                    changedSegments++
                    lastChangedSegIdx = s
                }
            }

            val isInterference = changedSegments >= max(1, minChangedSegments)
            val status = if (isInterference) "INTERFERENCE" else "OK"

            if (isInterference) {
                lastSingleSegIndex = -1
                singleSegStreak = 0
                saveInterferenceMatLocked(rectifiedMat, currentSeq, effectiveFrameMs)
                Log.d(
                    TAG,
                    String.format(
                        Locale.US,
                        "INTERFERENCE: changedSegs=%d/%d (min=%d), maxSegDistSq=%.1f (thr=%.1f), totalDistSq=%.1f",
                        changedSegments,
                        numSegments,
                        minChangedSegments,
                        maxSegDistSq,
                        segDistSqThreshold,
                        totalDistSq
                    )
                )
            } else {
                var refUpdated = false
                if (changedSegments == 0) {
                    lastSingleSegIndex = -1
                    singleSegStreak = 0
                    refVec = vec.copyOf()
                    refUpdated = true
                } else {
                    if (lastChangedSegIdx == lastSingleSegIndex) {
                        singleSegStreak++
                    } else {
                        lastSingleSegIndex = lastChangedSegIdx
                        singleSegStreak = 1
                    }
                    if (singleSegStreak >= max(1, singleChangeConfirmFrames)) {
                        refVec = vec.copyOf()
                        lastSingleSegIndex = -1
                        singleSegStreak = 0
                        refUpdated = true
                    }
                }

                if (refUpdated) {
                    appendCsvLocked(
                        currentSeq, sourceSeq, effectiveFrameMs, nowMs,
                        true, "REF_UPDATED", true, centroidShift, maxCornerShift,
                        changedSegments, maxSegDistSq, totalDistSq
                    )
                    return false
                }
            }

            appendCsvLocked(
                currentSeq, sourceSeq, effectiveFrameMs, nowMs,
                true, status, false, centroidShift, maxCornerShift,
                changedSegments, maxSegDistSq, totalDistSq
            )

            return isInterference
        }
    }
}
