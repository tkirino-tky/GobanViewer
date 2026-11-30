import android.os.Environment
import android.os.SystemClock
import android.util.Log
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.Point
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

class BorderInterferenceProbe(
    private val borderThickness: Int = 30,
    private val segmentsPerSide: Int = 10,
    private val skipFramesAfterReady: Int = 2,
    private val warmupFrames: Int = 3,
    private val moveThresholdPx: Double = 8.0,
    private val segDistSqThreshold: Double = 3000.0,
    private val minChangedSegments: Int = 2,
    private val singleChangeConfirmFrames: Int = 2,
    private val saveInterferenceImage: Boolean = true
) {
    companion object {
        private const val TAG = "BorderInterferenceProbe"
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

    private fun createSessionFolderName(): String {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.JAPAN).format(Date())
        return "session_$stamp"
    }

    private fun startNewSessionLocked() {
        currentSessionFolderName = createSessionFolderName()
        logDir = null
        csvFile = null
        headerWritten = false
        ensureLogDirLocked()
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
                "READY基準リセット: borderThickness=$borderThickness, skip=$skipFramesAfterReady, warmup=$warmupFrames, segThrSq=$segDistSqThreshold, minSegs=$minChangedSegments, singleStreak=$singleChangeConfirmFrames, saveImg=$saveInterferenceImage, log=${csvFile?.absolutePath}"
            )
        }
    }

    fun onAbortOrReset() {
        synchronized(lock) {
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

    private fun ensureLogDirLocked() {
        if (logDir != null && csvFile != null) return
        try {
            val downloadDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            val dir = File(File(downloadDir, "GobanViewer_Interference"), currentSessionFolderName)
            if (!dir.exists()) {
                dir.mkdirs()
            }
            logDir = dir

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
            Log.e(TAG, "ログディレクトリ・CSV初期化エラー", e)
        }
    }

    private fun saveInterferenceMatLocked(mat: Mat, seq: Long, frameMs: Long) {
        if (!saveInterferenceImage || mat.empty()) return
        ensureLogDirLocked()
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
        ensureLogDirLocked()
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

    fun extractBorderMedianVector(rectifiedMat: Mat): DoubleArray {
        val h = rectifiedMat.rows()
        val w = rectifiedMat.cols()
        val ch = rectifiedMat.channels()
        if (rectifiedMat.empty() || h <= 0 || w <= 0 || ch < 3) {
            return DoubleArray(0)
        }

        val t = max(1, min(borderThickness, min(h, w) / 4))
        val n = max(1, segmentsPerSide)

        val strips = listOf(
            intArrayOf(0, 0, w, t),
            intArrayOf(0, h - t, w, h),
            intArrayOf(0, t, t, h - t),
            intArrayOf(w - t, t, w, h - t)
        )

        val buf = ByteArray(ch)
        val outList = ArrayList<Double>(strips.size * n * 3)

        for (s in strips) {
            val sx0 = max(0, s[0])
            val sy0 = max(0, s[1])
            val sx1 = min(w, s[2])
            val sy1 = min(h, s[3])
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

    /**
     * 境界部（1線周辺・外周帯のすぐ内側）に石が置かれた可能性があるか簡易チェックする。
     * 該当する場合は true を返し、参照値（refVec）の更新対象から外す。
     */
    private fun hasBoundaryStoneCandidate(rectifiedMat: Mat, changedSegIdx: Int): Boolean {
        if (changedSegIdx < 0 || rectifiedMat.empty()) return false
        val h = rectifiedMat.rows()
        val w = rectifiedMat.cols()
        val ch = rectifiedMat.channels()
        if (h < 100 || w < 100 || ch < 3) return false

        val innerStart = max(1, borderThickness)
        val innerEnd = min(min(h, w) / 2, innerStart + 24)
        if (innerEnd <= innerStart) return false

        val sideIdx = changedSegIdx / max(1, segmentsPerSide)
        val buf = ByteArray(ch)
        var lumSum = 0.0
        var count = 0

        val step = 2
        when (sideIdx) {
            0 -> {
                for (y in innerStart until innerEnd step step) {
                    for (x in 0 until w step step) {
                        rectifiedMat.get(y, x, buf)
                        lumSum += 0.299 * (buf[2].toInt() and 0xFF) + 0.587 * (buf[1].toInt() and 0xFF) + 0.114 * (buf[0].toInt() and 0xFF)
                        count++
                    }
                }
            }
            1 -> {
                val yFrom = max(0, h - innerEnd)
                val yTo = max(yFrom + 1, h - innerStart)
                for (y in yFrom until yTo step step) {
                    for (x in 0 until w step step) {
                        rectifiedMat.get(y, x, buf)
                        lumSum += 0.299 * (buf[2].toInt() and 0xFF) + 0.587 * (buf[1].toInt() and 0xFF) + 0.114 * (buf[0].toInt() and 0xFF)
                        count++
                    }
                }
            }
            2 -> {
                for (y in 0 until h step step) {
                    for (x in innerStart until innerEnd step step) {
                        rectifiedMat.get(y, x, buf)
                        lumSum += 0.299 * (buf[2].toInt() and 0xFF) + 0.587 * (buf[1].toInt() and 0xFF) + 0.114 * (buf[0].toInt() and 0xFF)
                        count++
                    }
                }
            }
            else -> {
                val xFrom = max(0, w - innerEnd)
                val xTo = max(xFrom + 1, w - innerStart)
                for (y in 0 until h step step) {
                    for (x in xFrom until xTo step step) {
                        rectifiedMat.get(y, x, buf)
                        lumSum += 0.299 * (buf[2].toInt() and 0xFF) + 0.587 * (buf[1].toInt() and 0xFF) + 0.114 * (buf[0].toInt() and 0xFF)
                        count++
                    }
                }
            }
        }
        if (count == 0) return false
        val meanLum = lumSum / count
        return meanLum < 65.0 || meanLum > 220.0
    }

    /**
     * @return true のとき INTERFERENCE と判定された
     */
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

            val isInterference = changedSegments >= minChangedSegments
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
                } else if (changedSegments == 1 && !hasBoundaryStoneCandidate(rectifiedMat, lastChangedSegIdx)) {
                    if (lastChangedSegIdx == lastSingleSegIndex) {
                        singleSegStreak++
                    } else {
                        lastSingleSegIndex = lastChangedSegIdx
                        singleSegStreak = 1
                    }
                    if (singleSegStreak >= max(1, singleChangeConfirmFrames)) {
                        refVec = vec.copyOf()
                        refUpdated = true
                    }
                } else {
                    lastSingleSegIndex = -1
                    singleSegStreak = 0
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
