package com.github.tkirino.gobanviewer

import android.util.Log
import com.github.tkirino.gobanreader.vision.YoloCornerDetector
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect

class BoardPipelineManager {

    companion object {
        private const val TAG = "BoardPipeline"
    }

    /**
     * 正方形クロップを行い、YOLO検出による正方形内ローカル座標の4隅を返す
     */
    fun processFrameStep1And2(fullSrcMat: Mat, yoloDetector: YoloCornerDetector): List<Point>? {
        if (fullSrcMat.empty()) return null

        val width = fullSrcMat.cols()
        val height = fullSrcMat.rows()

        val squareSize = minOf(width, height)
        val startX = (width - squareSize) / 2
        val startY = (height - squareSize) / 2
        val guideRect = Rect(startX, startY, squareSize, squareSize)

        val squareMat = Mat(fullSrcMat, guideRect).clone()

        // YOLOによるコーナー検出の実行（正方形画像内での検出）
        val detectionResult = yoloDetector.detectCorners(squareMat, Rect(0, 0, squareSize, squareSize))
        squareMat.release()

        if (detectionResult == null || detectionResult.corners.size != 4) {
            return null
        }

        // GobanReaderと同様に、オフセットは足さず正方形クロップ内のローカル座標をそのまま返す
        return detectionResult.corners
    }
}
