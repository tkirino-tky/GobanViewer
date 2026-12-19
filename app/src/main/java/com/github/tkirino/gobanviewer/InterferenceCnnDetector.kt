package com.github.tkirino.gobanviewer

import android.content.Context
import android.util.Log
import org.opencv.core.Core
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
        private const val OUTER_MARGIN = 13
        private const val LEFT_X0 = OUTER_MARGIN
        private const val RIGHT_X0 = 450
    }

    data class EvalResult(
        val blocked: Boolean,
        val maxProb: Float,
        val leftProb: Float,
        val rightProb: Float,
        val reason: String,
        val hitEdge: String = "NONE",
        val hitProb: Float = 0f
    )

    private data class EdgeSpec(
        val name: String,
        val rotateCode: Int?
    )

    // 画像右辺を時計回り90°回転して下端へ持っていき、左辺を反時計回り90°回転して下端へ持ってくる
    private val edgeSpecs = listOf(
        EdgeSpec("BOT", null),
        EdgeSpec("RIGHT", Core.ROTATE_90_CLOCKWISE),
        EdgeSpec("TOP", Core.ROTATE_180),
        EdgeSpec("LEFT", Core.ROTATE_90_COUNTERCLOCKWISE)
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
                    val channel = fis.channel
                    val mapped: MappedByteBuffer = channel.map(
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
            reason = "interpreter_null",
            hitEdge = "INIT",
            hitProb = 1f
        )
        if (rectifiedBgr.empty() || rectifiedBgr.cols() < 988 || rectifiedBgr.rows() < 988) {
            return EvalResult(
                blocked = true,
                maxProb = 1f,
                leftProb = 1f,
                rightProb = 1f,
                reason = "invalid_size",
                hitEdge = "SIZE",
                hitProb = 1f
            )
        }

        var overallMaxProb = 0f
        var botLeftProb = 0f
        var botRightProb = 0f
        var bestEdge = "NONE"

        return try {
            for (spec in edgeSpecs) {
                val rotated = Mat()
                try {
                    if (spec.rotateCode != null) {
                        Core.rotate(rectifiedBgr, rotated, spec.rotateCode)
                    } else {
                        rectifiedBgr.copyTo(rotated)
                    }

                    if (rotated.cols() < 988 || rotated.rows() < 988) {
                        return EvalResult(true, 1f, 1f, 1f, "invalid_rotated_size", spec.name, 1f)
                    }

                    val lProb = runPatch(rotated, Rect(LEFT_X0, Y0, PATCH_W, PATCH_H))
                    if (lProb.isNaN()) {
                        return EvalResult(true, 1f, lProb, botRightProb, "nan_prob", "${spec.name}_L", 1f)
                    }
                    if (spec.name == "BOT") botLeftProb = lProb
                    if (lProb > overallMaxProb) {
                        overallMaxProb = lProb
                        bestEdge = "${spec.name}_L"
                    }
                    if (lProb >= threshold) {
                        return EvalResult(
                            blocked = true,
                            maxProb = lProb,
                            leftProb = if (spec.name == "BOT") lProb else botLeftProb,
                            rightProb = botRightProb,
                            reason = "cnn_threshold",
                            hitEdge = "${spec.name}_L",
                            hitProb = lProb
                        )
                    }

                    val rProb = runPatch(rotated, Rect(RIGHT_X0, Y0, PATCH_W, PATCH_H))
                    if (rProb.isNaN()) {
                        return EvalResult(true, 1f, botLeftProb, rProb, "nan_prob", "${spec.name}_R", 1f)
                    }
                    if (spec.name == "BOT") botRightProb = rProb
                    if (rProb > overallMaxProb) {
                        overallMaxProb = rProb
                        bestEdge = "${spec.name}_R"
                    }
                    if (rProb >= threshold) {
                        return EvalResult(
                            blocked = true,
                            maxProb = rProb,
                            leftProb = botLeftProb,
                            rightProb = if (spec.name == "BOT") rProb else botRightProb,
                            reason = "cnn_threshold",
                            hitEdge = "${spec.name}_R",
                            hitProb = rProb
                        )
                    }
                } finally {
                    rotated.release()
                }
            }

            EvalResult(
                blocked = false,
                maxProb = overallMaxProb,
                leftProb = botLeftProb,
                rightProb = botRightProb,
                reason = "ok",
                hitEdge = bestEdge,
                hitProb = overallMaxProb
            )
        } catch (e: Exception) {
            Log.e(TAG, "干渉CNN推論エラー", e)
            EvalResult(true, 1f, 1f, 1f, "exception", "EXC", 1f)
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
