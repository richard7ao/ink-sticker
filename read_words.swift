// Reads the words in a picture with Apple's Vision text reader, on this Mac only.
// usage: swift read_words.swift <picture>      prints every line it can read, top to bottom
import Vision
import ImageIO
import Foundation

guard CommandLine.arguments.count == 2,
      let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: CommandLine.arguments[1]) as CFURL, nil),
      let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
  FileHandle.standardError.write("usage: read_words.swift <picture>\n".data(using: .utf8)!); exit(64)
}
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.usesLanguageCorrection = false
try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
let lines = (req.results ?? []).sorted { $0.boundingBox.maxY > $1.boundingBox.maxY }.compactMap { $0.topCandidates(1).first?.string }
print(lines.joined(separator: " | "))
