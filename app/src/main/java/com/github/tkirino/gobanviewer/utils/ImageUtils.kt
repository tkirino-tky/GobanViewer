package com.github.tkirino.gobanviewer.utils

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream

object ImageUtils {

    /**
     * ImageProxy から Bitmap を生成し、適切な向きに回転補正する
     */
    fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val buffer = image.planes[0].buffer
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)

        val rotationDegrees = image.imageInfo.rotationDegrees
        if (rotationDegrees == 0) return bitmap

        val matrix = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    /**
     * 中央の正方形（1:1）領域を切り出し、指定サイズ（例: 1000x1000）にリサイズする
     */
    fun cropToSquareAndResize(bitmap: Bitmap, targetSize: Int): Bitmap {
        val width = bitmap.width
        val height = bitmap.height

        val dimension = width.coerceAtMost(height)
        val x = (width - dimension) / 2
        val y = (height - dimension) / 2
        val squareBitmap = Bitmap.createBitmap(bitmap, x, y, dimension, dimension)

        return Bitmap.createScaledBitmap(squareBitmap, targetSize, targetSize, true)
    }

    /**
     * Bitmap を PNG 形式のバイト配列に変換する
     */
    fun bitmapToPngByteArray(bitmap: Bitmap): ByteArray {
        val stream = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream)
        return stream.toByteArray()
    }
}
