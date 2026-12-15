import Foundation
import XCTest
@testable import CohereMetal

final class BeamTests: XCTestCase {
    func testBeamGateUsesExportedPiecesAndPreservesEndToken() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let vocab = """
        {"pieces":["▁Hello",",","▁","<end>","<pad>","3","É","東","<0xC3>","<0x2E>"],"special":[3,4]}
        """
        try Data(vocab.utf8).write(to: dir.appendingPathComponent("vocab.json"))
        let tokenizer = try Detokenizer(folder: dir)
        XCTAssertEqual(tokenizer.wordMask(vocab: 10, eos: 3), [1, 0, 0, 1, 0, 1, 1, 1, 1, 0])
    }
}
