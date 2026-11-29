package com.openvectorblur

object NativeFlow {
    init {
        System.loadLibrary("openvectorblur")
    }

    external fun initEngine()

    external fun computeBidirectionalVectors(
        prevGrayArr: ByteArray,
        currGrayArr: ByteArray,
        nextGrayArr: ByteArray,
        width: Int,
        height: Int,
        sensitivity: Float,
        outRgbaVectors: FloatArray
    )
}