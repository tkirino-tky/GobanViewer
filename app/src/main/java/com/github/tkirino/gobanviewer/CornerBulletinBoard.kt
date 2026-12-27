package com.github.tkirino.gobanviewer

import org.opencv.core.Point

/**
 * YOLOワーカーが廃物利用で書き込み、本流パイプラインが最新コーナーを読む掲示板。
 */
class CornerBulletinBoard {

    data class CornerEntry(
        val seq: Long,
        val timestampMs: Long,
        val corners: List<Point>?
    )

    data class Snapshot(
        val seq: Long,
        val timestampMs: Long,
        val corners: List<Point>?,
        val rectifiedPng: ByteArray?,
        val previewJpeg: ByteArray?,
        val inferenceMs: Long,
        val sourceModel: String,
        val interferenceBlocked: Boolean,
        val cnnMaxProb: Float,
        val yoloCompareSummary: String
    )

    private val cornerLock = Any()
    private var latestCornerEntry: CornerEntry = CornerEntry(
        seq = 0L,
        timestampMs = 0L,
        corners = null
    )

    private val snapshotLock = Any()
    @Volatile
    private var latestSnapshot: Snapshot = Snapshot(
        seq = 0L,
        timestampMs = 0L,
        corners = null,
        rectifiedPng = null,
        previewJpeg = null,
        inferenceMs = 0L,
        sourceModel = "NONE",
        interferenceBlocked = false,
        cnnMaxProb = 0f,
        yoloCompareSummary = ""
    )

    fun postCorners(seq: Long, timestampMs: Long, corners: List<Point>?) {
        val copied = corners?.map { Point(it.x, it.y) }
        synchronized(cornerLock) {
            latestCornerEntry = CornerEntry(
                seq = seq,
                timestampMs = timestampMs,
                corners = copied
            )
        }
    }

    fun readCorners(): CornerEntry = synchronized(cornerLock) {
        CornerEntry(
            seq = latestCornerEntry.seq,
            timestampMs = latestCornerEntry.timestampMs,
            corners = latestCornerEntry.corners?.map { Point(it.x, it.y) }
        )
    }

    fun clearCorners() {
        synchronized(cornerLock) {
            latestCornerEntry = CornerEntry(
                seq = latestCornerEntry.seq,
                timestampMs = 0L,
                corners = null
            )
        }
    }

    fun publish(snapshot: Snapshot) {
        synchronized(snapshotLock) {
            latestSnapshot = snapshot
        }
    }

    fun read(): Snapshot = synchronized(snapshotLock) { latestSnapshot }

    fun clear() {
        clearCorners()
        synchronized(snapshotLock) {
            latestSnapshot = Snapshot(
                seq = latestSnapshot.seq,
                timestampMs = 0L,
                corners = null,
                rectifiedPng = null,
                previewJpeg = null,
                inferenceMs = 0L,
                sourceModel = "NONE",
                interferenceBlocked = false,
                cnnMaxProb = 0f,
                yoloCompareSummary = ""
            )
        }
    }
}
