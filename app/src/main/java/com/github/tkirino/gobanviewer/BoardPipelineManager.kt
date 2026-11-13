package com.github.tkirino.gobanviewer

import android.util.Log
import com.github.tkirino.gobanreader.vision.YoloCornerDetector
import com.github.tkirino.gobanviewer.utils.DebugImageSaver
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.imgproc.Imgproc

class BoardPipelineManager {

    companion object {
        private const val TAG = "BoardPipeline"

        // 最後に正常合格した「クリーンな pass 画像」のグレイ表現を保持
        private var lastValidPassGrayMat: Mat? = null

        // 差分判定の閾値
        private const val CHANGE_RATIO_THRESHOLD = 0.06

        // サンプリング間隔の制御（画像保存・送信判定の頻度を0.5秒おきにする）
        private const val SAMPLING_INTERVAL_MS = 500L
        private var lastProcessedTime: Long = 0L
    }

    /**
     * 正方形クロップを行い、YOLO検出による正方形内ローカル座標の4隅を返す
     * （※デバッグ保存は DebugImageSaver.DEBUG_SAVE_ENABLED = false で完全にOFFに切り替え可能）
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

        // 1. YOLOによるコーナー検出は毎フレーム実行し、UI（緑の枠）をリアルタイムで追従させる
        val detectionResult = yoloDetector.detectCorners(squareMat, Rect(0, 0, squareSize, squareSize))

        if (detectionResult == null || detectionResult.corners.size != 4) {
            squareMat.release()
            return null
        }

        val corners = detectionResult.corners

        // 2. 差分判定および保存の処理（0.5秒おき）
        val currentTime = System.currentTimeMillis()
        if (currentTime - lastProcessedTime >= SAMPLING_INTERVAL_MS) {
            lastProcessedTime = currentTime

            val grayMat = Mat()
            Imgproc.cvtColor(squareMat, grayMat, Imgproc.COLOR_BGR2GRAY)
            Imgproc.GaussianBlur(grayMat, grayMat, org.opencv.core.Size(5.0, 5.0), 0.0)

            var hasLargeInterference = false
            val refMat = lastValidPassGrayMat
            if (refMat != null && !refMat.empty()) {
                val diffMat = Mat()
                Core.absdiff(grayMat, refMat, diffMat)

                val threshMat = Mat()
                Imgproc.threshold(diffMat, threshMat, 25.0, 255.0, Imgproc.THRESH_BINARY)

                val nonZeroPixels = Core.countNonZero(threshMat)
                val totalPixels = threshMat.total().toDouble()
                val changeRatio = nonZeroPixels / totalPixels

                if (changeRatio > CHANGE_RATIO_THRESHOLD) {
                    hasLargeInterference = true
                }

                diffMat.release()
                threshMat.release()
            }

            if (hasLargeInterference) {
                // 【不合格】デバッグセーブが有効な場合のみ保存
                DebugImageSaver.saveMatToDownloadDir(squareMat, "fail", "yolo_fail")
                grayMat.release()
            } else {
                // 【合格】デバッグセーブが有効な場合のみ保存
                DebugImageSaver.saveMatToDownloadDir(squareMat, "pass", "yolo_pass")

                lastValidPassGrayMat?.release()
                lastValidPassGrayMat = grayMat.clone()
                grayMat.release()
            }
        }

        squareMat.release()
        return corners
    }
}
