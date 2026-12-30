// ファイル名: app/src/main/java/com/github/tkirino/gobanviewer/network/NetworkClient.kt
package com.github.tkirino.gobanviewer.network

import android.os.Handler
import android.os.Looper
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.util.concurrent.TimeUnit

class NetworkClient(
    private val onResponseCallback: (Boolean, String) -> Unit
) {
    private val httpClient = OkHttpClient()
    private val uploadClient = httpClient.newBuilder()
        .connectTimeout(1500, TimeUnit.MILLISECONDS)
        .writeTimeout(3000, TimeUnit.MILLISECONDS)
        .readTimeout(3000, TimeUnit.MILLISECONDS)
        .build()
    private val mainHandler = Handler(Looper.getMainLooper())

    /**
     * 指定されたPCのIPアドレス（または127.0.0.1など）に対して Ready 信号をHTTP POST送信する
     */
    fun sendReadySignal(targetIp: String) {
        val pcUrl = "http://$targetIp:8080/ready"
        val requestBody = "".toRequestBody("text/plain".toMediaType())
        val request = Request.Builder()
            .url(pcUrl)
            .post(requestBody)
            .build()

        httpClient.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                mainHandler.post {
                    onResponseCallback(false, "PCへのReady信号送信失敗 (${targetIp}): ${e.message}")
                }
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    mainHandler.post {
                        if (response.isSuccessful) {
                            onResponseCallback(true, "PC(${targetIp})へ Ready 信号を送信しました！ (${response.code})")
                        } else {
                            onResponseCallback(false, "PC側エラー応答 (${targetIp}): ${response.code}")
                        }
                    }
                }
            }
        })
    }

    /**
     * 干渉チェックCNNを通過した 1000x1000 PNG を PC へ同期 POST する（500ms ワーカーから呼ぶ用）
     */
    fun postApprovedPng(
        targetIp: String,
        pngBytes: ByteArray,
        path: String = "/upload"
    ): Boolean {
        if (targetIp.isBlank() || pngBytes.isEmpty()) return false
        val pcUrl = "http://$targetIp:8080$path"
        val requestBody = pngBytes.toRequestBody("image/png".toMediaType())
        val request = Request.Builder()
            .url(pcUrl)
            .post(requestBody)
            .build()

        return try {
            uploadClient.newCall(request).execute().use { response ->
                response.isSuccessful
            }
        } catch (_: IOException) {
            false
        }
    }
}
