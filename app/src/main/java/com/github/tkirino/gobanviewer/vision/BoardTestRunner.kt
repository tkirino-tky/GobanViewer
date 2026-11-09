package com.github.tkirino.gobanreader.vision

import android.util.Log
import org.opencv.core.Mat
import org.opencv.core.Rect

object BoardTestRunner {

    /**
     * ステップ①（サイズ確認・正方形化）とステップ②（YOLOコーナー検出）をテスト実行し、
     * ログに結果を出力する関数
     */
    fun testStep1And2(fullSrcMat: Mat, yoloDetector: YoloCornerDetector) {
        if (fullSrcMat.empty()) {
            Log.e("BoardTest", "【テストエラー】入力画像が空です。")
            return
        }

        // ==========================================
        // ステップ ①: 画像サイズの確認と正方形の確保
        // ==========================================
        val width = fullSrcMat.cols()
        val height = fullSrcMat.rows()
        Log.d("BoardTest", "【ステップ①確認】入力画像サイズ -> 幅: $width px, 高さ: $height px")

        if (width != height) {
            Log.w("BoardTest", "【ステップ①警告】画像が正方形ではありません。中央を1:1にクロップします。")
        }

        val squareSize = minOf(width, height)
        val startX = (width - squareSize) / 2
        val startY = (height - squareSize) / 2
        val guideRect = Rect(startX, startY, squareSize, squareSize)

        val squareMat = Mat(fullSrcMat, guideRect).clone()
        Log.d("BoardTest", "【ステップ①完了】正方形クロップサイズ: ${squareMat.cols()} x ${squareMat.rows()}")

        // ==========================================
        // ステップ ②: YOLOによるコーナー検出の実行
        // ==========================================
        Log.d("BoardTest", "【ステップ②開始】YOLOコーナー検出を実行中...")

        val detectionResult = yoloDetector.detectCorners(squareMat, Rect(0, 0, squareSize, squareSize))

        if (detectionResult == null || detectionResult.corners.size != 4) {
            val count = detectionResult?.corners?.size ?: 0
            Log.e("BoardTest", "【ステップ②失敗】YOLOが4つのコーナーを正常に検出できませんでした。(検出数: $count)")
            squareMat.release()
            return
        }

        val rawCorners = detectionResult.corners
        Log.d("BoardTest", "【ステップ②成功】YOLOが検出した4隅の生座標（スケール復元後）:")
        Log.d("BoardTest", "  - 左上 (TL): x=${rawCorners[0].x}, y=${rawCorners[0].y}")
        Log.d("BoardTest", "  - 右上 (TR): x=${rawCorners[1].x}, y=${rawCorners[1].y}")
        Log.d("BoardTest", "  - 右下 (BR): x=${rawCorners[2].x}, y=${rawCorners[2].y}")
        Log.d("BoardTest", "  - 左下 (BL): x=${rawCorners[3].x}, y=${rawCorners[3].y}")

        squareMat.release()
        Log.d("BoardTest", "=== ステップ①・②のテストが正常に終了しました ===")
    }
}
