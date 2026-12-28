package com.github.tkirino.gobanviewer.vision

import com.github.tkirino.gobanviewer.utility.CornerUtils
import org.opencv.core.Point
import kotlin.math.hypot

enum class CornerEngineMode { YOLO, YOLO2 }
enum class CornerRunPolicy { AUTO, FORCE_YOLO, FORCE_YOLO2 }

data class Yolo2RatioCalibration(
    val ratioDenominator: Double,
    val sourceSeq: Long
)

class CornerCalibrationManager {
    companion object {
        const val YOLO_RATIO_DENOMINATOR = 24.0
    }

    @Volatile
    var policy: CornerRunPolicy = CornerRunPolicy.FORCE_YOLO

    @Volatile
    var yolo2Calibration: Yolo2RatioCalibration? = null
        private set

    /**
     * 同一フレームで得た YOLO 拡張済み4隅（1/24）と YOLO2 外形4隅から、
     * YOLO2 用の拡張比率（分母）を算出する。掲示板にはまだ触れない。
     */
    fun calibrateFromSameFrame(
        seq: Long,
        yoloExpandedCorners: List<Point>,
        yolo2OuterCorners: List<Point>
    ): Boolean {
        if (yoloExpandedCorners.size != 4 || yolo2OuterCorners.size != 4) return false

        val ratios = mutableListOf<Double>()
        for (i in 0 until 4) {
            val o0 = yolo2OuterCorners[i]
            val o1 = yolo2OuterCorners[(i + 1) % 4]
            val e0 = yoloExpandedCorners[i]
            val e1 = yoloExpandedCorners[(i + 1) % 4]

            val outerLen = hypot(o1.x - o0.x, o1.y - o0.y)
            val expandedLen = hypot(e1.x - e0.x, e1.y - e0.y)
            if (outerLen < 1.0) return false

            val deltaRatio = (expandedLen - outerLen) / outerLen
            if (deltaRatio.isFinite() && deltaRatio > 1e-4) {
                ratios.add(deltaRatio)
            }
        }
        if (ratios.isEmpty()) return false

        val sorted = ratios.sorted()
        val medianRatio = (sorted[ratios.size / 2] + sorted[(ratios.size - 1) / 2]) * 0.5
        val denom = 1.0 / medianRatio
        if (!denom.isFinite() || denom !in 2.0..200.0) return false

        yolo2Calibration = Yolo2RatioCalibration(ratioDenominator = denom, sourceSeq = seq)
        return true
    }

    /**
     * 同一の拡張関数。YOLO も YOLO2 も同じ仕様で拡張フレーム4隅を返す。
     */
    fun computeExpandedCorners(
        corners: List<Point>,
        mode: CornerEngineMode
    ): List<Point>? {
        if (corners.size != 4) return null
        return when (mode) {
            CornerEngineMode.YOLO ->
                CornerUtils.calculateExpandedCornersByRatio(corners, YOLO_RATIO_DENOMINATOR)
            CornerEngineMode.YOLO2 -> {
                val denom = yolo2Calibration?.ratioDenominator ?: return null
                CornerUtils.calculateExpandedCornersByRatio(corners, denom)
            }
        }
    }

    fun resolveActiveMode(yoloMissStreak: Int = 0): CornerEngineMode? {
        return when (policy) {
            CornerRunPolicy.FORCE_YOLO -> CornerEngineMode.YOLO
            CornerRunPolicy.FORCE_YOLO2 -> if (yolo2Calibration != null) CornerEngineMode.YOLO2 else null
            CornerRunPolicy.AUTO -> {
                if (yolo2Calibration != null && yoloMissStreak >= 2) CornerEngineMode.YOLO2
                else CornerEngineMode.YOLO
            }
        }
    }
}
