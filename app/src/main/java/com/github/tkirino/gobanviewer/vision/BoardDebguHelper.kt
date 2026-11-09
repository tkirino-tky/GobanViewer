package com.github.tkirino.gobanreader.vision

import android.util.Log
import org.opencv.core.Mat
import org.opencv.core.Rect

/**
 * 碁盤画像の前処理（ステップ①）とYOLOコーナー検出（ステップ②）を
 * ワンステップずつ安全に検証・実行するためのヘルパーファイル
 */
object BoardDebugHelper {

    /**
     * ステップ① & ② の実行関数
     * @param fullSrcMat カメラ等から得られた元画像 (Mat)
     * @param yoloDetector 既存の YoloCornerDetector インスタンス
     */
    fun runStep1And2(fullSrcMat: Mat, yoloDetector: YoloCornerDetector) {
        if (fullSrcMat.empty()) {
            Log.e("BoardDebugHelper", "【ステップ①エラー】入力された画像が空（empty）です。")
            return
        }

        // ==========================================
        // ステップ ①: 画像サイズの確認と正方形の確保
        // ==========================================
        val width = fullSrcMat.cols()
        val height = fullSrcMat.rows()
        Log.d("BoardDebugHelper", "【ステップ①確認】入力画像サイズ -> 幅: $width px, 高さ: $height px")

        if (width != height) {
            Log.w("BoardDebugHelper", "【ステップ①警告】画像が正方形ではありません。中央を1:1にクロップします。")
        }

        // 1:1正方形を切り出すためのガイド矩形（guideRect）を作成
        val squareSize = minOf(width, height)
        val startX = (width - squareSize) / 2
        val startY = (height - squareSize) / 2
        val guideRect = Rect(startX, startY, squareSize, squareSize)

        // 正方形画像にクロップ
        val squareMat = Mat(fullSrcMat, guideRect).clone()
        Log.d("BoardDebugHelper", "【ステップ①完了】正方形クロップサイズ: ${squareMat.cols()} x ${squareMat.rows()}")

        // ==========================================
        // ステップ ②: YOLOによるコーナー検出の実行
        // ==========================================
        Log.d("BoardDebugHelper", "【ステップ②開始】YOLOコーナー検出を実行中...")

        // YoloCornerDetector の detectCorners を呼び出し
        // ※ 内部で640x640にリサイズ・推論され、元の正方形サイズにスケール復元されます[cite: 7]
        val detectionResult = yoloDetector.detectCorners(squareMat, Rect(0, 0, squareSize, squareSize))

        if (detectionResult == null || detectionResult.corners.size != 4) {
            val detectedCount = detectionResult?.corners?.size ?: 0
            Log.e("BoardDebugHelper", "【ステップ②失敗】YOLOが4つのコーナーを正常に検出できませんでした。(検出数: $detectedCount)")
            squareMat.release()
            return
        }

        val rawCorners = detectionResult.corners
        Log.d("BoardDebugHelper", "【ステップ②成功】YOLOが検出した4隅の生座標（スケール復元後）:")
        Log.d("BoardDebugHelper", "  - 左上 (TL): x=${rawCorners[0].x}, y=${rawCorners[0].y}")
        Log.d("BoardDebugHelper", "  - 右上 (TR): x=${rawCorners[1].x}, y=${rawCorners[1].y}")
        Log.d("BoardDebugHelper", "  - 右下 (BR): x=${rawCorners[2].x}, y=${rawCorners[2].y}")
        Log.d("BoardDebugHelper", "  - 左下 (BL): x=${rawCorners[3].x}, y=${rawCorners[3].y}")

        // メモリ解放
        squareMat.release()
        Log.d("BoardDebugHelper", "=== ステップ①・②の検証が正常に終了しました ===")
    }
}
