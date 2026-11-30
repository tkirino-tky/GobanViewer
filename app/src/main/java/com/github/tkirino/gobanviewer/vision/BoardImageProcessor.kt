package com.github.tkirino.gobanviewer.vision

import android.content.Context
import android.util.Log
import com.github.tkirino.gobanviewer.config.DebugConfig
import com.github.tkirino.gobanviewer.utility.CornerUtils
import org.opencv.core.Mat
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 碁盤フレームの処理・矩形化およびGobanRecorder送信前処理を行うクラス
 */
object BoardImageProcessor {

    private const val TAG = "BoardImageProcessor"

    /**
     * カメラフレームとYOLO検出結果から、JPG元画像と1000x1000矩形化PNGを準備・保存・送信する
     */
    fun processAndPrepareImages(
        context: Context,
        fullSrcMat: Mat,
        rawCorners: List<org.opencv.core.Point>
    ): Pair<ByteArray?, ByteArray?> {
        if (fullSrcMat.empty() || rawCorners.size != 4) {
            Log.w(TAG, "無効なフレームまたはコーナー数です。")
            return Pair(null, null)
        }

        // --- 1. 元画像のJPGデータの準備 ---
        val originalJpgMat = Mat()
        fullSrcMat.copyTo(originalJpgMat)
        val mobd = org.opencv.core.MatOfByte()
        org.opencv.imgcodecs.Imgcodecs.imencode(".jpg", originalJpgMat, mobd)
        val originalJpgBytes = mobd.toArray()

        // デバッグフラグが有効な場合、元画像JPGをローカルストレージに保存（確認用）
        if (DebugConfig.DEBUG_SAVE_YOLO) {
            saveDebugImage(context, originalJpgBytes, "yolo_original", "jpg")
        }
        originalJpgMat.release()
        mobd.release()

        // --- 2. CornerUtils を用いた余白付き拡張 & BoardRectifier による 1000x1000 矩形化 (PNG) ---
        val expandedCorners = CornerUtils.calculateExpandedCorners60(rawCorners)

        // BoardRectifier で 1000x1000 の正方形にパースペクティブ変換（矩形化）
        val rectifiedMat = BoardRectifier.rectify(fullSrcMat, expandedCorners)

        val pngMobd = org.opencv.core.MatOfByte()
        org.opencv.imgcodecs.Imgcodecs.imencode(".png", rectifiedMat, pngMobd)
        val rectifiedPngBytes = pngMobd.toArray()

        // デバッグフラグが有効な場合、1000x1000矩形化画像をローカルストレージに保存して目視確認できるようにする
        if (DebugConfig.DEBUG_SAVE_RECTIFIED) {
            saveDebugImage(context, rectifiedPngBytes, "rectified_1000x1000", "png")
        }

        rectifiedMat.release()
        pngMobd.release()

        return Pair(originalJpgBytes, rectifiedPngBytes)
    }

    /**
     * デバッグ用画像の保存ヘルパー（フラグにより出力制御、関数自体は維持）
     */
    private fun saveDebugImage(context: Context, imageBytes: ByteArray, prefix: String, extension: String) {
        try {
            val timeStamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.JAPAN).format(Date())
            val dir = File(context.getExternalFilesDir(null), "GobanDebugImages")
            if (!dir.exists()) {
                dir.mkdirs()
            }
            // 修正箇所: ${prefix} として変数を正確に区切る
            val file = File(dir, "${prefix}_$timeStamp.$extension")
            FileOutputStream(file).use { fos ->
                fos.write(imageBytes)
            }
            Log.d(TAG, "デバッグ画像を保存しました: ${file.absolutePath}")
        } catch (e: Exception) {
            Log.e(TAG, "デバッグ画像の保存に失敗しました", e)
        }
    }
}