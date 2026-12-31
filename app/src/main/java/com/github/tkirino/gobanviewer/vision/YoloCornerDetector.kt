package com.github.tkirino.gobanviewer.vision

import android.graphics.Bitmap
import android.util.Log
import com.github.tkirino.gobanviewer.utility.CornerUtils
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
 * YOLOv8/v11 囲碁盤4隅コーナー検出器 (GobanReaderオリジナル版)
 */
class YoloCornerDetector(private val interpreter: Interpreter) {

    private val inputSize = 640
    private val confThreshold = 0.25f
    private val mergeDistance = 30.0f

    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(1 * inputSize * inputSize * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }
    private val intValues = IntArray(inputSize * inputSize)

    // 四隅座標の時系列ログ確認用
    private var prevCorners: List<Point>? = null
    private var frameCounter: Long = 0
    private var lastDiagLogMs: Long = 0L

    data class DetectionCandidate(
        val cx: Float,
        val cy: Float,
        val conf: Float
    )

    data class DetectionResult(
        val corners: List<Point>
    )

    fun detectCorners(fullSrcMat: Mat, guideRect: Rect): DetectionResult? {
        if (fullSrcMat.empty()) return null

        // 1. OpenCV Mat -> Bitmap (640x640 ARGB_8888) 変換
        val rgbMat = Mat()
        Imgproc.cvtColor(fullSrcMat, rgbMat, Imgproc.COLOR_BGR2RGB)

        val resizedMat = Mat()
        Imgproc.resize(rgbMat, resizedMat, Size(inputSize.toDouble(), inputSize.toDouble()))
        rgbMat.release()

        val bitmap = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(resizedMat, bitmap)
        resizedMat.release()

        try {
            // 2. Bitmap -> Float ByteBuffer (1, 640, 640, 3) 変換
            fillInputByteBuffer(bitmap)

            // 3. TFLite 推論実行 [1, 8, 8400]
            val outputArray = Array(1) { Array(8) { FloatArray(8400) } }

            try {
                interpreter.run(inputBuffer, outputArray)
            } catch (e: Exception) {
                Log.e("YoloCornerDetector", "TFLite 推論実行エラー", e)
                return null
            }

            // 4. 生出力の解析（モデル出力 0..inputSize 基準）
            val predictions = outputArray[0]
            val rawCandidates = mutableListOf<DetectionCandidate>()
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
                    rawCandidates.add(DetectionCandidate(cx, cy, maxClassConf))
                }
            }

            if (rawCandidates.isEmpty()) {
                logDiagnosticsIfNeeded(0, 0, maxSeenConf)
                return null
            }

            // 5. 重複除去 (NMS)
            rawCandidates.sortByDescending { it.conf }
            val mergedPoints = mutableListOf<DetectionCandidate>()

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

            // ============================================================================
            // [座標単位の境界 - 変更・削除禁止]
            // 1. YOLO推論出力(cx, cy)とNMS重複除去はモデル入力サイズ(inputSize=640)空間で行う。
            // 2. 下記の scaleX / scaleY で元画像(fullSrcMat)の実ピクセル座標(px)へ一度だけ変換し、
            //    以降は呼び出し元(BoardPipelineManager)を含めすべて単一px座標系で扱い、
            //    この境界より下流へ相対座標や640基準の換算を持ち込まないこと。
            // ============================================================================
            val scaleX = fullSrcMat.cols().toFloat() / inputSize.toFloat()
            val scaleY = fullSrcMat.rows().toFloat() / inputSize.toFloat()

            val pts = top4Points.map {
                Point((it.cx * scaleX).toDouble(), (it.cy * scaleY).toDouble())
            }

            // 7. 幾何判定による 4隅決定 (TL, TR, BR, BL)
            val sumPts = pts.map { it.x + it.y }
            val diffPts = pts.map { it.x - it.y }

            val tlIdx = sumPts.indices.minByOrNull { sumPts[it] } ?: 0
            val brIdx = sumPts.indices.maxByOrNull { sumPts[it] } ?: 0
            val trIdx = diffPts.indices.maxByOrNull { diffPts[it] } ?: 0
            val blIdx = diffPts.indices.minByOrNull { diffPts[it] } ?: 0

            val orderedCorners = listOf(pts[tlIdx], pts[trIdx], pts[brIdx], pts[blIdx])

            // [修正開始] YOLOで得られた4隅座標をその場で0.75マス分外側へ拡張し、後続の基準座標とする
            val expandedCorners = CornerUtils.calculateExpandedCorners60(orderedCorners)
            // [修正終了]

            // 8. 四隅座標の時系列ログ出力
            frameCounter++
            val tl = expandedCorners[0]
            val tr = expandedCorners[1]
            val br = expandedCorners[2]
            val bl = expandedCorners[3]

            val deltaStr = prevCorners?.let { prev ->
                String.format(
                    "dTL(%.1f,%.1f) dTR(%.1f,%.1f) dBR(%.1f,%.1f) dBL(%.1f,%.1f)",
                    tl.x - prev[0].x, tl.y - prev[0].y,
                    tr.x - prev[1].x, tr.y - prev[1].y,
                    br.x - prev[2].x, br.y - prev[2].y,
                    bl.x - prev[3].x, bl.y - prev[3].y
                )
            } ?: "dTL(0.0,0.0) dTR(0.0,0.0) dBR(0.0,0.0) dBL(0.0,0.0)"

            Log.d(
                "YoloCornerTS",
                String.format(
                    "#%d TL(%.1f,%.1f) TR(%.1f,%.1f) BR(%.1f,%.1f) BL(%.1f,%.1f) | %s",
                    frameCounter,
                    tl.x, tl.y,
                    tr.x, tr.y,
                    br.x, br.y,
                    bl.x, bl.y,
                    deltaStr
                )
            )
            prevCorners = expandedCorners.map { Point(it.x, it.y) }

            return DetectionResult(
                corners = expandedCorners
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
                "YoloCornerDetector",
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
                inputBuffer.putFloat(((valPixel shr 16) and 0xFF) / 255.0f) // R
                inputBuffer.putFloat(((valPixel shr 8) and 0xFF) / 255.0f)  // G
                inputBuffer.putFloat((valPixel and 0xFF) / 255.0f)         // B
            }
        }
        inputBuffer.rewind()
    }
}