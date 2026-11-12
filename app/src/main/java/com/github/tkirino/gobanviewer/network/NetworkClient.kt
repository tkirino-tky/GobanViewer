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

class NetworkClient(
    private val onResponseCallback: (Boolean, String) -> Unit
) {
    private val httpClient = OkHttpClient()
    private val mainHandler = Handler(Looper.getMainLooper())

    /**
     * PCへ Ready 信号（準備完了通知）をHTTP POST送信する
     */
    fun sendReadySignal(pcUrl: String = "http://192.168.40.120:8080/ready") {
        val requestBody = "".toRequestBody("text/plain".toMediaType())
        val request = Request.Builder()
            .url(pcUrl)
            .post(requestBody)
            .build()

        httpClient.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                mainHandler.post {
                    onResponseCallback(false, "PCへのReady信号送信失敗: ${e.message}")
                }
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    mainHandler.post {
                        if (response.isSuccessful) {
                            onResponseCallback(true, "PCへ Ready 信号を送信しました！ (${response.code})")
                        } else {
                            onResponseCallback(false, "PC側エラー応答: ${response.code}")
                        }
                    }
                }
            }
        })
    }
}
