package com.openvectorblur

object NativeFlow {
    init {
        System.loadLibrary("openvectorblur")
    }

    external fun initEngine()

    /**
     * @param overlayTracking keep tracking motion behind static overlays (banners, text, translucent GUI)
     *                        and keep opaque overlays sharp.
     * @param fineDetail      slower, finer flow for small / fast / low-contrast detail (asphalt, grass).
     * Cheap when nothing changed; call it before exporting or previewing.
     */
    external fun configure(overlayTracking: Boolean, fineDetail: Boolean)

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