package com.github.tkirino.gobanviewer

import android.util.Log
import com.github.tkirino.gobanreader.vision.YoloCornerDetector
import org.opencv.core.Mat
import org.opencv.core.Rect

/**
 * 碁盤の画像処理パイプラインを管理するクラス
 * （どの関数がどこに属するかを明確にするため、通常のクラスとして定義しています）
 */
class BoardPipelineManager {

    companion object {
        private const val TAG = "BoardPipeline"
    }

    /**
     * ステップ①（正方形クロップ）とステップ②（YOLO検出）を実行し、
     * ログに結果を出力する関数
     */
    fun processFrameStep1And2(fullSrcMat: Mat, yoloDetector: YoloCornerDetector) {
        if (fullSrcMat.empty()) {
            Log.e(TAG, "【エラー】入力された画像フレームが空です。")
            return
        }

        // ==========================================
        // ステップ ①: 画像サイズの確認と正方形化の処理
        // ==========================================
        val width = fullSrcMat.cols()
        val height = fullSrcMat.rows()
        Log.d(TAG, "【ステップ①確認】入力画像サイズ -> 幅: $width px, 高さ: $height px")

        val squareSize = minOf(width, height)
        val startX = (width - squareSize) / 2
        val startY = (height - squareSize) / 2
        val guideRect = Rect(startX, startY, squareSize, squareSize)

        // 中央を1:1正方形に切り出す
        val squareMat = Mat(fullSrcMat, guideRect).clone()
        Log.d(TAG, "【ステップ①完了】正方形クロップサイズ: ${squareMat.cols()} x ${squareMat.rows()} (起点: x=$startX, y=$startY)")

        // ==========================================
        // ステップ ②: YOLOによるコーナー検出の実行
        // ==========================================
        Log.d(TAG, "【ステップ②開始】YOLOコーナー検出を実行中...")

        val detectionResult = yoloDetector.detectCorners(squareMat, Rect(0, 0, squareSize, squareSize))

        if (detectionResult == null || detectionResult.corners.size != 4) {
            val detectedCount = detectionResult?.corners?.size ?: 0
            Log.e(TAG, "【ステップ②失敗】YOLOが4つのコーナーを正常に検出できませんでした。(検出数: $detectedCount)")
            squareMat.release()
            return
        }

        val rawCorners = detectionResult.corners
        Log.d(TAG, "【ステップ②成功】YOLOが検出した4隅の生座標（正方形座標系）:")
        Log.d(TAG, "  - 左上 (TL): x=${rawCorners[0].x}, y=${rawCorners[0].y}")
        Log.d(TAG, "  - 右上 (TR): x=${rawCorners[1].x}, y=${rawCorners[1].y}")
        Log.d(TAG, "  - 右下 (BR): x=${rawCorners[2].x}, y=${rawCorners[2].y}")
        Log.d(TAG, "  - 左下 (BL): x=${rawCorners[3].x}, y=${rawCorners[3].y}")

        // メモリ解放
        squareMat.release()
        Log.d(TAG, "=== ステップ①・②の処理が正常に終了しました ===")
    }
}
