package com.github.tkirino.gobanviewer.utils

import android.graphics.Bitmap
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.Mat
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// =====================================================================
// 【重要】軽々しく消したり仕様変更したりするな！！
// YOLO判定の合格・不合格画像を Download ディレクトリに保存し、
// 後日いつでも性能を再検証できるようにするための永続的なデバッグ用関数群です。
// =====================================================================
object DebugImageSaver {
    private const val TAG = "DebugImageSaver"
    var DEBUG_SAVE_ENABLED: Boolean = true // フラグで容易にON/OFF制御可能

    fun saveMatToDownloadDir(mat: Mat, subDirName: String, prefix: String) {
        if (!DEBUG_SAVE_ENABLED) return
        if (mat.empty()) return

        try {
            val downloadsDir = android.os.Environment.getExternalStoragePublicDirectory(
                android.os.Environment.DIRECTORY_DOWNLOADS
            )
            val targetDir = File(downloadsDir, "GobanViewer_Debug/$subDirName")
            if (!targetDir.exists()) {
                targetDir.mkdirs()
            }

            val timeStamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.getDefault()).format(Date())
            val file = File(targetDir, "${prefix}_$timeStamp.jpg")

            // OpenCV Mat を Bitmap に変換して JPEG として保存
            val bitmap = Bitmap.createBitmap(mat.cols(), mat.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(mat, bitmap)

            val stream = FileOutputStream(file)
            bitmap.compress(Bitmap.CompressFormat.JPEG, 90, stream)
            stream.flush()
            stream.close()
            bitmap.recycle()

            Log.d(TAG, "デバッグ画像を保存しました: ${file.absolutePath}")
        } catch (e: Exception) {
            Log.e(TAG, "デバッグ画像の保存に失敗しました", e)
        }
    }
}
