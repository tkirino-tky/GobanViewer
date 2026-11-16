package com.github.tkirino.gobanviewer

import android.util.Log
import com.github.tkirino.gobanreader.vision.YoloCornerDetector
import com.github.tkirino.gobanviewer.utility.CornerUtils
import com.github.tkirino.gobanviewer.vision.BoardRectifier
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.imgproc.Imgproc

class BoardPipelineManager {

    companion object {
        private const val TAG = "BoardPipeline"
        private var lastValidPassGrayMat: Mat? = null
        private const val CHANGE_RATIO_THRESHOLD = 0.06
        private const val SAMPLING_INTERVAL_MS = 500L
        private var lastProcessedTime: Long = 0L
    }

    /**
     * カメラの生フレームから中央正方形を切り出し、その局所座標系でYOLO検出とCornerUtils拡張を一貫して行う
     */
    fun processFrameAndGetRectified(fullSrcMat: Mat, yoloDetector: YoloCornerDetector): Pair<Mat?, List<Point>?> {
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

        if (detectionResult == null || detectionResult.corners.size != 4) {
            squareMat.release()
            return Pair(null, null)
        }

        val rawCorners = detectionResult.corners

        // 3. 同じ局所座標系（正方形基準）の中で CornerUtils による余白拡張を適用
        val expandedCorners = CornerUtils.calculateExpandedCorners(rawCorners)

        // 4. BoardRectifier で 1000x1000 の正方形にパースペクティブ変換（矩形化）
        val rectifiedMat = BoardRectifier.rectify(squareMat, expandedCorners)

        squareMat.release()
        return Pair(rectifiedMat, rawCorners)
    }
}
