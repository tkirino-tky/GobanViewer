package com.github.tkirino.gobanviewer

import android.content.Context
import android.os.Environment
import android.os.SystemClock
import android.util.Log
import com.github.tkirino.gobanreader.vision.YoloCornerDetector
import com.github.tkirino.gobanviewer.config.DebugConfig
import com.github.tkirino.gobanviewer.utility.CornerUtils
import com.github.tkirino.gobanviewer.vision.BoardRectifier
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class BoardPipelineManager {

    companion object {
        private const val TAG = "BoardPipeline"
        private var lastValidPassGrayMat: Mat? = null
        private var lastValidSquareGrayMat: Mat? = null

        // 粗いブロック（32x32セル）で比較したとき、変化ブロック割合がこの値を超えたら過大変化とみなす
        private const val CHANGE_RATIO_THRESHOLD = 0.08
        // ブロック差分としてカウントする1セルあたりの平均輝度差しきい値
        private const val BLOCK_DIFF_THRESHOLD = 18.0
        // 粗い比較用のブロック分割数（32x32セル → 1000px換算で約31px四方相当）
        private const val COARSE_GRID_SIZE = 32
        // 過大変化がこのフレーム数連続したら、手の干渉ではなくカメラ位置変更とみなして基準を更新する
        private const val POSITION_CHANGE_RESET_FRAMES = 4

        // 四隅より少し外側へ広げた外枠線上の遮断チェック用パラメータ
        // 1.0 で四隅そのまま、1.12 で中心から約12%外側へ広げた枠線を見る
        private const val OUTER_RING_SCALE = 1.12
        private const val EDGE_SAMPLES_PER_SIDE = 64
        private const val EDGE_POINT_DIFF_THRESHOLD = 22.0
        private const val EDGE_BLOCKED_RATIO_THRESHOLD = 0.12
        private const val EDGE_HALF_PATCH = 2

        private var consecutiveHighChangeCount: Int = 0
        private var consecutiveEdgeBlockCount: Int = 0
        private const val SAMPLING_INTERVAL_MS = 500L
        private var lastProcessedTime: Long = 0L

        // YOLOの検出結果を信頼し、一時的な検出抜けでも緑枠や4隅をすぐ手放さないための保持設定
        private const val MAX_CORNER_HOLD_FRAMES = 15
        private const val MAX_CORNER_HOLD_MS = 5000L
        private var lastValidCorners: List<Point>? = null
        private var lastValidCornersTimeMs: Long = 0L
        private var cornerHoldCount: Int = 0

        private fun clearHeldCorners() {
            lastValidCorners = null
            lastValidCornersTimeMs = 0L
            cornerHoldCount = 0
        }
    }

    private fun toGrayMat(squareMat: Mat): Mat {
        val gray = Mat()
        when (squareMat.channels()) {
            4 -> Imgproc.cvtColor(squareMat, gray, Imgproc.COLOR_RGBA2GRAY)
            3 -> Imgproc.cvtColor(squareMat, gray, Imgproc.COLOR_BGR2GRAY)
            1 -> squareMat.copyTo(gray)
            else -> Imgproc.cvtColor(squareMat, gray, Imgproc.COLOR_BGR2GRAY)
        }
        return gray
    }

    private fun patchMeanGray(gray: Mat, cx: Int, cy: Int): Double {
        val cols = gray.cols()
        val rows = gray.rows()
        if (cols <= 0 || rows <= 0) return 0.0

        val x0 = max(0, cx - EDGE_HALF_PATCH)
        val x1 = min(cols - 1, cx + EDGE_HALF_PATCH)
        val y0 = max(0, cy - EDGE_HALF_PATCH)
        val y1 = min(rows - 1, cy + EDGE_HALF_PATCH)
        if (x1 < x0 || y1 < y0) return 0.0

        val sub = gray.submat(y0, y1 + 1, x0, x1 + 1)
        val meanVal = Core.mean(sub).`val`[0]
        sub.release()
        return meanVal
    }

    private fun expandCornersOutward(corners: List<Point>, scale: Double): List<Point> {
        if (corners.size != 4) return corners
        var cx = 0.0
        var cy = 0.0
        for (p in corners) {
            cx += p.x
            cy += p.y
        }
        cx /= corners.size.toDouble()
        cy /= corners.size.toDouble()

        return corners.map { p ->
            Point(
                cx + (p.x - cx) * scale,
                cy + (p.y - cy) * scale
            )
        }
    }

    /**
     * 検出された4隅より少し外側の枠線（OUTER_RING_SCALE）上をサンプリングし、
     * 石の着手による盤内変化と区別しつつ、外から入ってくる手・指の遮断を検知する。
     *
     * @return true: 外枠の遮断なし（または初回基準設定・位置変更リセット）、false: 外枠の遮断疑い
     */
    private fun passesBorderLineOcclusionCheck(squareMat: Mat, corners: List<Point>): Boolean {
        val currGray = toGrayMat(squareMat)
        val prevGray = lastValidSquareGrayMat

        if (prevGray == null || prevGray.empty() || prevGray.size() != currGray.size()) {
            prevGray?.release()
            lastValidSquareGrayMat = currGray
            consecutiveEdgeBlockCount = 0
            return true
        }

        if (corners.size != 4) {
            prevGray.release()
            lastValidSquareGrayMat = currGray
            return true
        }

        val outerCorners = expandCornersOutward(corners, OUTER_RING_SCALE)
        var totalSamples = 0
        var changedSamples = 0

        for (side in 0 until 4) {
            val pStart = outerCorners[side]
            val pEnd = outerCorners[(side + 1) % 4]
            for (step in 0..EDGE_SAMPLES_PER_SIDE) {
                val t = step.toDouble() / EDGE_SAMPLES_PER_SIDE.toDouble()
                val px = (pStart.x + (pEnd.x - pStart.x) * t).roundToInt()
                val py = (pStart.y + (pEnd.y - pStart.y) * t).roundToInt()

                val currVal = patchMeanGray(currGray, px, py)
                val prevVal = patchMeanGray(prevGray, px, py)
                totalSamples++
                if (abs(currVal - prevVal) >= EDGE_POINT_DIFF_THRESHOLD) {
                    changedSamples++
                }
            }
        }

        val edgeChangeRatio = if (totalSamples > 0) {
            changedSamples.toDouble() / totalSamples.toDouble()
        } else {
            0.0
        }

        if (edgeChangeRatio > EDGE_BLOCKED_RATIO_THRESHOLD) {
            consecutiveEdgeBlockCount++
            if (consecutiveEdgeBlockCount >= POSITION_CHANGE_RESET_FRAMES) {
                Log.d(
                    TAG,
                    "外枠の遮断/変化が${consecutiveEdgeBlockCount}フレーム連続 → カメラ位置変更とみなして基準を更新 (外枠変化率=${String.format("%.3f", edgeChangeRatio)})"
                )
                prevGray.release()
                lastValidSquareGrayMat = currGray
                consecutiveEdgeBlockCount = 0
                return true
            }

            Log.d(
                TAG,
                "外枠遮断チェック不合格 (${consecutiveEdgeBlockCount}/${POSITION_CHANGE_RESET_FRAMES}): 外枠変化率=${String.format("%.3f", edgeChangeRatio)} ($changedSamples/$totalSamples)"
            )
            currGray.release()
            return false
        }

        consecutiveEdgeBlockCount = 0
        prevGray.release()
        lastValidSquareGrayMat = currGray
        return true
    }

    /**
     * 1000x1000矩形化前の squareMat 段階で、直前の有効通過フレームとの粗いブロック差分を調べ、
     * 手や異物混入などによる過大な変化（interference）を一次試験で弾く。
     * カメラ位置調整などで過大変化が連続した場合は基準画像を更新して復帰できるようにする。
     *
     * @return true: 通過（干渉なし、初回基準設定、または位置変更後の基準更新）、false: 一次試験不合格（干渉疑い）
     */
    private fun passesCoarseInterferenceCheck(squareMat: Mat): Boolean {
        val currGray = Mat()
        Imgproc.cvtColor(squareMat, currGray, Imgproc.COLOR_BGR2GRAY)

        val currCoarse = Mat()
        Imgproc.resize(
            currGray,
            currCoarse,
            Size(COARSE_GRID_SIZE.toDouble(), COARSE_GRID_SIZE.toDouble()),
            0.0,
            0.0,
            Imgproc.INTER_AREA
        )
        currGray.release()

        val prevCoarse = lastValidPassGrayMat
        if (prevCoarse == null || prevCoarse.empty() || prevCoarse.size() != currCoarse.size()) {
            prevCoarse?.release()
            lastValidPassGrayMat = currCoarse
            consecutiveHighChangeCount = 0
            return true
        }

        val diffMat = Mat()
        Core.absdiff(currCoarse, prevCoarse, diffMat)

        val totalCells = COARSE_GRID_SIZE * COARSE_GRID_SIZE
        var changedCells = 0
        val buf = ByteArray(totalCells)
        diffMat.get(0, 0, buf)
        diffMat.release()

        for (b in buf) {
            val diffVal = (b.toInt() and 0xFF).toDouble()
            if (diffVal >= BLOCK_DIFF_THRESHOLD) {
                changedCells++
            }
        }

        val changeRatio = changedCells.toDouble() / totalCells.toDouble()
        if (changeRatio > CHANGE_RATIO_THRESHOLD) {
            consecutiveHighChangeCount++
            if (consecutiveHighChangeCount >= POSITION_CHANGE_RESET_FRAMES) {
                Log.d(
                    TAG,
                    "過大変化が${consecutiveHighChangeCount}フレーム連続 → カメラ位置変更とみなして基準を更新 (変化ブロック率=${String.format("%.3f", changeRatio)})"
                )
                prevCoarse.release()
                lastValidPassGrayMat = currCoarse
                consecutiveHighChangeCount = 0
                clearHeldCorners()
                return true
            }

            Log.d(
                TAG,
                "一次試験不合格（干渉疑い ${consecutiveHighChangeCount}/${POSITION_CHANGE_RESET_FRAMES}）: 変化ブロック率=${String.format("%.3f", changeRatio)} ($changedCells/$totalCells)"
            )
            currCoarse.release()
            return false
        }

        // 正常範囲の変化なので連続過大変化カウンタをリセットし、基準フレームを更新して通過
        consecutiveHighChangeCount = 0
        prevCoarse.release()
        lastValidPassGrayMat = currCoarse
        return true
    }

    private fun saveRejectedImage(mat: Mat, reasonTag: String) {
        if (!DebugConfig.DEBUG_SAVE_REJECTED || mat.empty()) return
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
            val downloadDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
            val dir = File(downloadDir, "GobanViewer_Rejected")
            if (!dir.exists()) {
                dir.mkdirs()
            }
            val file = File(dir, "rejected_${reasonTag}_$timeStamp.jpg")
            FileOutputStream(file).use { fos ->
                fos.write(bytes)
            }
            Log.d(TAG, "不合格画像を保存しました ($reasonTag): ${file.absolutePath}")
        } catch (e: Exception) {
            Log.e(TAG, "不合格画像の保存に失敗しました ($reasonTag)", e)
        }
    }

    /**
     * カメラの生フレームから中央正方形を切り出し、その局所座標系でYOLO検出とCornerUtils拡張を一貫して行う
     */
    fun processFrameAndGetRectified(
        fullSrcMat: Mat,
        yoloDetector: YoloCornerDetector,
        context: Context? = null
    ): Pair<Mat?, List<Point>?> {
        if (fullSrcMat.empty()) return Pair(null, null)

        val width = fullSrcMat.cols()
        val height = fullSrcMat.rows()

        // 1. すべての基準となる中央正方形の切り出し（ここを原点・基準系とする）
        val squareSize = minOf(width, height)
        val startX = (width - squareSize) / 2
        val startY = (height - squareSize) / 2
        val guideRect = Rect(startX, startY, squareSize, squareSize)

        val squareMat = Mat(fullSrcMat, guideRect)

        // 2. クロップされた正方形Matに対してYOLO検出を実行
        val detectionResult = yoloDetector.detectCorners(squareMat, Rect(0, 0, squareSize, squareSize))
        val nowMs = SystemClock.elapsedRealtime()

        val rawCorners: List<Point> = if (detectionResult != null && detectionResult.corners.size == 4) {
            val freshCorners = detectionResult.corners.map { Point(it.x, it.y) }
            lastValidCorners = freshCorners
            lastValidCornersTimeMs = nowMs
            cornerHoldCount = 0
            freshCorners
        } else {
            val detectedCount = detectionResult?.corners?.size ?: 0
            Log.d(
                TAG,
                "REJECT [YOLO_NO_QUAD]: corners=$detectedCount/4 (square=${squareSize}x${squareSize})"
            )

            val held = lastValidCorners
            val canHold = held != null &&
                    held.size == 4 &&
                    cornerHoldCount < MAX_CORNER_HOLD_FRAMES &&
                    (nowMs - lastValidCornersTimeMs) <= MAX_CORNER_HOLD_MS

            if (canHold && held != null) {
                cornerHoldCount++
                Log.d(
                    TAG,
                    "HOLD [CORNER_FALLBACK]: 直近4隅を短時間保持 (${cornerHoldCount}/${MAX_CORNER_HOLD_FRAMES}, elapsed=${nowMs - lastValidCornersTimeMs}ms)"
                )
                held.map { Point(it.x, it.y) }
            } else {
                clearHeldCorners()
                saveRejectedImage(squareMat, "yolo_no_corners")
                squareMat.release()
                return Pair(null, null)
            }
        }

        // 3. 1000x1000変換前の一次試験
        // 3a. 四隅より少し外側の枠線遮断チェック（石の着手と区別しつつ手・指の侵入を検知）
        if (!passesBorderLineOcclusionCheck(squareMat, rawCorners)) {
            Log.d(
                TAG,
                "REJECT [EDGE_OCCLUSION]: passesBorderLineOcclusionCheck=false (edgeBlockStreak=$consecutiveEdgeBlockCount/$POSITION_CHANGE_RESET_FRAMES)"
            )
            saveRejectedImage(squareMat, "edge_occlusion_reject")
            squareMat.release()
            return Pair(null, null)
        }

        // 3b. 粗いブロック差分による過大変化の除外
        if (!passesCoarseInterferenceCheck(squareMat)) {
            Log.d(
                TAG,
                "REJECT [DIFF_MOTION]: passesCoarseInterferenceCheck=false (highChangeStreak=$consecutiveHighChangeCount/$POSITION_CHANGE_RESET_FRAMES)"
            )
            saveRejectedImage(squareMat, "interference_reject")
            squareMat.release()
            return Pair(null, null)
        }

        // 4. 同じ局所座標系（正方形基準）の中で CornerUtils による余白拡張を適用
        val expandedCorners = CornerUtils.calculateExpandedCorners(rawCorners)

        // 5. BoardRectifier で 1000x1000 の正方形にパースペクティブ変換（矩形化）
        val rectifiedMat = BoardRectifier.rectify(squareMat, expandedCorners)

        squareMat.release()
        return Pair(rectifiedMat, rawCorners)
    }
}
