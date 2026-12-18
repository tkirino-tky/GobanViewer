package com.github.tkirino.gobanviewer

import android.content.Context
import android.util.Log
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.imgproc.Imgproc
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class InterferenceCnnDetector(
    context: Context,
    private val assetName: String = "detect_interference_float32.tflite",
    private val threshold: Float = 0.3f
) {
    companion object {
        private const val TAG = "InterferenceCnnDetector"
        private const val PATCH_H = 51
        private const val PATCH_W = 537
        private const val CHANNELS = 3
        private const val Y0 = 936
        private const val Y1 = 987
    }

    data class EvalResult(
        val blocked: Boolean,
        val maxProb: Float,
        val leftProb: Float,
        val rightProb: Float,
        val reason: String
    )

    private val interpreter: Interpreter? = loadInterpreter(context.applicationContext, assetName)
    private val inputBuffer: ByteBuffer = ByteBuffer
        .allocateDirect(1 * PATCH_H * PATCH_W * CHANNELS * 4)
        .order(ByteOrder.nativeOrder())
    private val outputBuffer = FloatArray(1)

    private fun loadInterpreter(ctx: Context, name: String): Interpreter? {
        return try {
            ctx.assets.openFd(name).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    val mapped: MappedByteBuffer = fis.channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        afd.startOffset,
                        afd.declaredLength
                    )
                    val options = Interpreter.Options().apply {
                        setNumThreads(2)
                    }
                    Log.d(TAG, "干渉CNNモデル読込成功: $name")
                    Interpreter(mapped, options)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "干渉CNNモデルの読込に失敗: $name", e)
            null
        }
    }

    fun evaluateRectifiedBgr(rectifiedBgr: Mat): EvalResult {
        val interp = interpreter ?: return EvalResult(
            blocked = true,
            maxProb = 1f,
            leftProb = 1f,
            rightProb = 1f,
            reason = "interpreter_null"
        )
        if (rectifiedBgr.empty() || rectifiedBgr.cols() < 988 || rectifiedBgr.rows() < 988) {
            return EvalResult(
                blocked = true,
                maxProb = 1f,
                leftProb = 1f,
                rightProb = 1f,
                reason = "invalid_size"
            )
        }

        return try {
            val leftProb = runPatch(rectifiedBgr, Rect(13, Y0, PATCH_W, PATCH_H))
            val rightProb = runPatch(rectifiedBgr, Rect(450, Y0, PATCH_W, PATCH_H))
            if (leftProb.isNaN() || rightProb.isNaN()) {
                EvalResult(true, 1f, leftProb, rightProb, "nan_prob")
            } else {
                val maxProb = maxOf(leftProb, rightProb)
                val blocked = maxProb >= threshold
                EvalResult(
                    blocked = blocked,
                    maxProb = maxProb,
                    leftProb = leftProb,
                    rightProb = rightProb,
                    reason = if (blocked) "cnn_threshold" else "ok"
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "干渉CNN推論エラー", e)
            EvalResult(true, 1f, 1f, 1f, "exception")
        }
    }

    private fun runPatch(rectifiedBgr: Mat, roi: Rect): Float {
        val subBgr = Mat(rectifiedBgr, roi)
        val rgb = Mat()
        Imgproc.cvtColor(subBgr, rgb, Imgproc.COLOR_BGR2RGB)
        subBgr.release()

        val totalPixels = PATCH_W * PATCH_H
        val bgrBytes = ByteArray(totalPixels * CHANNELS)
        rgb.get(0, 0, bgrBytes)
        rgb.release()

        inputBuffer.rewind()
        val fb = inputBuffer.asFloatBuffer()
        var i = 0
        while (i < bgrBytes.size) {
            val v = (bgrBytes[i].toInt() and 0xFF) / 255.0f
            fb.put(v)
            i++
        }
        inputBuffer.rewind()

        outputBuffer[0] = 1.0f
        interpreter?.run(inputBuffer, outputBuffer)
        return outputBuffer[0]
    }

    fun close() {
        interpreter?.close()
    }
}
