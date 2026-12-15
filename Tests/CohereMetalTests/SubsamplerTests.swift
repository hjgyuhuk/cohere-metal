import Metal
import XCTest
@testable import CohereMetal

final class SubsamplerTests: XCTestCase {
    // Moving the same input by one output row moves it across the tile seams. Every interior
    // output should move with it, including a final tile with only one depthwise output.
    func testTimeShiftAcrossTileBoundaries() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["COHERE_METAL_DIR"] != nil,
                          "Set COHERE_METAL_DIR to a standard model bundle")
        let engine = try Engine()
        let width = engine.cfg.encoder.dim
        let frames = Engine.subTileRows * 8 + 1
        let stats = engine.melStats.contents().assumingMemoryBound(to: SIMD2<Float>.self)
        for i in 0..<128 { stats[i] = SIMD2(0, 1) }

        func subsample(shift: Int) throws -> [Float] {
            let input = engine.melBuf.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<((frames - shift) * 128) {
                input[i] = Float(((i + shift * 128) * 37) % 251 - 125) / 128
            }
            let (t, t1, t2, t3) = engine.frames((frames - shift) * engine.cfg.mel.hop)
            let cb = try XCTUnwrap(engine.gpu.queue.makeCommandBuffer())
            let pass = Pass(cb)
            engine.encodeSubsampler(pass, T: t, T1: t1, T2: t2, T3: t3)
            pass.end()
            let result = engine.gpu.buffer(bytes: t3 * width * 4)
            let blit = try XCTUnwrap(cb.makeBlitCommandEncoder())
            blit.copy(from: engine.x, sourceOffset: 0, to: result, destinationOffset: 0, size: result.length)
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            let values = result.contents().assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: values, count: t3 * width))
        }

        let original = try subsample(shift: 0)
        let shifted = try subsample(shift: 8)
        // Three stride-2 filters have radius 7. Discard the differently padded left edge.
        let interior = original.dropFirst(2 * width)
        XCTAssertTrue(interior.contains { $0 != 0 })
        XCTAssertTrue(interior.elementsEqual(shifted.dropFirst(width)))
    }
}
