// ファイル名: app/src/main/java/com/github/tkirino/gobanviewer/network/NetworkClient.kt
package com.github.tkirino.gobanviewer.network

import android.os.Handler
import android.os.Looper
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.MultipartBody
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
     * プレビュー用JPEGと1000x1000盤面PNGをマルチパート形式でPCへHTTP POST送信する
     */
    fun sendStartWithImages(
        jpegByteArray: ByteArray,
        pngByteArray: ByteArray,
        pcUrl: String = "http://192.168.40.120:8080/start"
    ) {
        val requestBody = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "jpeg",
                "preview.jpg",
                jpegByteArray.toRequestBody("image/jpeg".toMediaTypeOrNull())
            )
            .addFormDataPart(
                "png",
                "board_1000.png",
                pngByteArray.toRequestBody("image/png".toMediaTypeOrNull())
            )
            .build()

        val request = Request.Builder()
            .url(pcUrl)
            .post(requestBody)
            .build()

        httpClient.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                mainHandler.post {
                    onResponseCallback(false, "PC送信失敗: ${e.message}")
                }
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    mainHandler.post {
                        if (response.isSuccessful) {
                            onResponseCallback(true, "PCへのStart信号＆画像送信成功！ (${response.code})")
                        } else {
                            onResponseCallback(false, "PC側エラー応答: ${response.code}")
                        }
                    }
                }
            }
        })
    }

    /**
     * 互換性のための従来メソッド（必要に応じて利用）
     */
    fun sendPngToPC(pngByteArray: ByteArray, pcUrl: String = "http://192.168.40.120:8080/upload") {
        val requestBody = pngByteArray.toRequestBody("image/png".toMediaType())
        val request = Request.Builder()
            .url(pcUrl)
            .post(requestBody)
            .build()

        httpClient.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                mainHandler.post {
                    onResponseCallback(false, "PC送信失敗: ${e.message}")
                }
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    mainHandler.post {
                        if (response.isSuccessful) {
                            onResponseCallback(true, "PCへの送信成功！ (${response.code})")
                        } else {
                            onResponseCallback(false, "PC側エラー応答: ${response.code}")
                        }
                    }
                }
            }
        })
    }
}
