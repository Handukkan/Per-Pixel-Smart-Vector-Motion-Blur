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
     * @param fastMotion      recover vectors for very fast motion (camera moving forward or zooming over
     *                        ground, hard pans): pixels that leave the frame can not be verified and used
     *                        to be discarded, which left the fastest pixels without blur.
     * Cheap when nothing changed; call it before exporting or previewing.
     */
    external fun configure(
        overlayTracking: Boolean,
        fineDetail: Boolean,
        largeMotion: Boolean,
        fastMotion: Boolean
    )

    /** Low-pass filters the output vectors for the shader's smooth look. Does not reset the flow cache. */
    external fun setSmoothVectors(on: Boolean)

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