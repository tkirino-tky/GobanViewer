package com.github.tkirino.gobanviewer.diagnostics

import android.util.Log

class YoloReadyEdgeWatcher(
    private val tag: String = "GobanEdge"
) {
    companion object {
        val shared: YoloReadyEdgeWatcher by lazy { YoloReadyEdgeWatcher() }
    }

    private var initialized = false
    private var lastReady: Boolean = false
    private var lastChangeMs: Long = 0L
    private var falseFrames: Int = 0
    private var dropCount: Int = 0

    @Synchronized
    fun onBulletinUpdate(
        frameId: Long,
        yoloReady: Boolean,
        boxCount: Int = -1,
        topScore: Float = -1f,
        reason: String = ""
    ) {
        val now = System.currentTimeMillis()

        if (!initialized) {
            initialized = true
            lastReady = yoloReady
            lastChangeMs = now
            falseFrames = if (yoloReady) 0 else 1
            Log.i(
                tag,
                "[INIT] frame=$frameId yolo_ready=$yoloReady boxes=$boxCount " +
                        "score=${"%.3f".format(topScore)} reason=$reason"
            )
            return
        }

        when {
            // 本命：true -> false の立ち下がり
            lastReady && !yoloReady -> {
                dropCount++
                val prevTrueMs = now - lastChangeMs
                falseFrames = 1
                lastReady = false
                lastChangeMs = now
                Log.w(
                    tag,
                    "[DROP #$dropCount] frame=$frameId true->false afterTrueMs=${prevTrueMs}ms " +
                            "boxes=$boxCount score=${"%.3f".format(topScore)} reason=$reason"
                )
            }

            // false -> true の復帰
            !lastReady && yoloReady -> {
                val downMs = now - lastChangeMs
                Log.i(
                    tag,
                    "[RECOVER] frame=$frameId false->true downMs=${downMs}ms " +
                            "falseFrames=$falseFrames boxes=$boxCount score=${"%.3f".format(topScore)}"
                )
                falseFrames = 0
                lastReady = true
                lastChangeMs = now
            }

            // false 継続中（長引いたときだけ間引いて記録）
            !yoloReady -> {
                falseFrames++
                if (falseFrames == 15 || falseFrames % 60 == 0) {
                    val downMs = now - lastChangeMs
                    Log.w(
                        tag,
                        "[STILL_FALSE] frame=$frameId downMs=${downMs}ms " +
                                "falseFrames=$falseFrames reason=$reason"
                    )
                }
            }

            // true 継続中
            else -> {
                falseFrames = 0
            }
        }
    }
}

