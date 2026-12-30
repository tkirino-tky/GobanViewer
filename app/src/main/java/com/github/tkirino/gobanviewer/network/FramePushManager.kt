// ファイル名: app/src/main/java/com/github/tkirino/gobanviewer/network/FramePushManager.kt
package com.github.tkirino.gobanviewer.network

import android.util.Log
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

class FramePushManager(
    private val networkClient: NetworkClient,
    private val path: String = "/upload",
    private val intervalMs: Long = 500L
) {
    private var executor: ScheduledExecutorService? = null
    private var future: ScheduledFuture<*>? = null

    @Volatile
    private var isRunning = false

    @Volatile
    private var targetIp = ""

    private var lastPushedSeq = -1L

    fun setTargetIp(ip: String) {
        targetIp = ip.trim()
    }

    fun start(
        getSeq: () -> Long,
        getPng: () -> ByteArray?,
        isStopped: () -> Boolean
    ) {
        stop()
        val ip = targetIp
        if (ip.isBlank()) {
            Log.w("FramePushManager", "PUSH_SKIP: targetIp is blank")
            return
        }

        lastPushedSeq = -1L
        isRunning = true

        val exec = Executors.newSingleThreadScheduledExecutor { r ->
            Thread(r, "ApprovedPngPusher").apply { isDaemon = true }
        }
        executor = exec
        future = exec.scheduleAtFixedRate({
            if (isStopped() || !isRunning) return@scheduleAtFixedRate
            val seq = getSeq()
            if (seq <= 0L || seq == lastPushedSeq) return@scheduleAtFixedRate
            val png = getPng() ?: return@scheduleAtFixedRate

            if (networkClient.postApprovedPng(ip, png, path)) {
                lastPushedSeq = seq
            }
        }, intervalMs, intervalMs, TimeUnit.MILLISECONDS)
    }

    fun stop() {
        isRunning = false
        future?.cancel(false)
        future = null
        executor?.shutdownNow()
        executor = null
    }
}
