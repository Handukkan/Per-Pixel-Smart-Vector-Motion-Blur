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
     * @param largeMotion     re-find objects that jump too far for the optical flow (block matching).
     * Cheap when nothing changed; call it before exporting or previewing.
     */
    external fun configure(overlayTracking: Boolean, fineDetail: Boolean, largeMotion: Boolean)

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