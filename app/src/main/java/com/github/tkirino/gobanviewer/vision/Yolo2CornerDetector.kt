package com.github.tkirino.gobanviewer.vision

import android.graphics.Bitmap
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * YOLO2 (board_corner_model2.tflite) 用の外形4隅検出器。
 * 既存の YoloCornerDetector.kt は改変せず、拡張フレーム算出(CornerUtils)は行わない。
 */
class Yolo2CornerDetector(
    private val interpreter: Interpreter,
    private val confThreshold: Float = 0.25f,
    private val mergeDistance: Float = 30.0f
) {
    private val inputSize = 640

    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * inputSize * inputSize * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    private val intValues = IntArray(inputSize * inputSize)

    private var frameCounter: Long = 0
    private var lastDiagLogMs: Long = 0L

    data class OuterDetectionResult(
        val corners: List<Point>, // [TL, TR, BR, BL] in fullSrcMat px
        val maxConf: Float
    )

    fun detectOuterCorners(fullSrcMat: Mat, guideRect: Rect): OuterDetectionResult? {
        if (fullSrcMat.empty()) return null

        val rgbMat = Mat()
        Imgproc.cvtColor(fullSrcMat, rgbMat, Imgproc.COLOR_BGR2RGB)

        val resizedMat = Mat()
        Imgproc.resize(rgbMat, resizedMat, Size(inputSize.toDouble(), inputSize.toDouble()))
        rgbMat.release()

        val bitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(resizedMat, bitmap)
        resizedMat.release()

        try {
            fillInputByteBuffer(bitmap)

            val outputArray = Array(1) { Array(8) { FloatArray(8400) } }
            try {
                interpreter.run(inputBuffer, outputArray)
            } catch (e: Exception) {
                Log.e("Yolo2CornerDetector", "TFLite 推論実行エラー", e)
                return null
            }

            val predictions = outputArray[0]
            val rawCandidates = mutableListOf<YoloCornerDetector.DetectionCandidate>()
            var maxSeenConf = 0.0f

            for (i in 0 until 8400) {
                var maxClassConf = 0.0f
                for (c in 4 until 8) {
                    val score = predictions[c][i]
                    if (score > maxClassConf) {
                        maxClassConf = score
                    }
                }
                if (maxClassConf > maxSeenConf) {
                    maxSeenConf = maxClassConf
                }

                if (maxClassConf >= confThreshold) {
                    val cx = predictions[0][i]
                    val cy = predictions[1][i]
                    rawCandidates.add(YoloCornerDetector.DetectionCandidate(cx, cy, maxClassConf))
                }
            }

            if (rawCandidates.isEmpty()) {
                logDiagnosticsIfNeeded(0, 0, maxSeenConf)
                return null
            }

            rawCandidates.sortByDescending { it.conf }
            val mergedPoints = mutableListOf<YoloCornerDetector.DetectionCandidate>()
            for (cand in rawCandidates) {
                var isDuplicate = false
                for (mPt in mergedPoints) {
                    val dist = sqrt((cand.cx - mPt.cx).pow(2) + (cand.cy - mPt.cy).pow(2))
                    if (dist < mergeDistance) {
                        isDuplicate = true
                        break
                    }
                }
                if (!isDuplicate) {
                    mergedPoints.add(cand)
                }
            }

            if (mergedPoints.size < 4) {
                logDiagnosticsIfNeeded(rawCandidates.size, mergedPoints.size, maxSeenConf)
                return null
            }
            val top4Points = mergedPoints.take(4)

            val scaleX = fullSrcMat.cols().toFloat() / inputSize.toFloat()
            val scaleY = fullSrcMat.rows().toFloat() / inputSize.toFloat()
            val pts = top4Points.map {
                Point((it.cx * scaleX).toDouble(), (it.cy * scaleY).toDouble())
            }

            val sumPts = pts.map { it.x + it.y }
            val diffPts = pts.map { it.x - it.y }
            val tlIdx = sumPts.indices.minByOrNull { sumPts[it] } ?: 0
            val brIdx = sumPts.indices.maxByOrNull { sumPts[it] } ?: 0
            val trIdx = diffPts.indices.maxByOrNull { diffPts[it] } ?: 0
            val blIdx = diffPts.indices.minByOrNull { diffPts[it] } ?: 0

            val orderedOuterCorners = listOf(pts[tlIdx], pts[trIdx], pts[brIdx], pts[blIdx])
            frameCounter++

            Log.d(
                "Yolo2CornerTS",
                String.format(
                    "#%d conf=%.3f TL(%.1f,%.1f) TR(%.1f,%.1f) BR(%.1f,%.1f) BL(%.1f,%.1f)",
                    frameCounter,
                    maxSeenConf,
                    orderedOuterCorners[0].x, orderedOuterCorners[0].y,
                    orderedOuterCorners[1].x, orderedOuterCorners[1].y,
                    orderedOuterCorners[2].x, orderedOuterCorners[2].y,
                    orderedOuterCorners[3].x, orderedOuterCorners[3].y
                )
            )

            return OuterDetectionResult(
                corners = orderedOuterCorners,
                maxConf = maxSeenConf
            )
        } finally {
            if (!bitmap.isRecycled) {
                bitmap.recycle()
            }
        }
    }

    private fun logDiagnosticsIfNeeded(rawCount: Int, mergedCount: Int, maxSeenConf: Float) {
        val now = android.os.SystemClock.elapsedRealtime()
        if (now - lastDiagLogMs >= 1000L) {
            lastDiagLogMs = now
            Log.d(
                "Yolo2CornerDetector",
                "未確定: raw=$rawCount, merged=$mergedCount, maxConf=$maxSeenConf, thr=$confThreshold"
            )
        }
    }

    private fun fillInputByteBuffer(bitmap: Bitmap) {
        inputBuffer.rewind()
        bitmap.getPixels(intValues, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        var pixel = 0
        for (i in 0 until inputSize) {
            for (j in 0 until inputSize) {
                val valPixel = intValues[pixel++]
                inputBuffer.putFloat(((valPixel shr 16) and 0xFF) / 255.0f)
                inputBuffer.putFloat(((valPixel shr 8) and 0xFF) / 255.0f)
                inputBuffer.putFloat((valPixel and 0xFF) / 255.0f)
            }
        }
        inputBuffer.rewind()
    }
}
