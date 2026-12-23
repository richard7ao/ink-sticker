// Subject masks and face boxes from Apple's Vision framework, on this Mac only (nothing leaves it).
// usage: swift subject_mask.swift <photo> <out-dir>
// writes <out-dir>/subject.png (every foreground thing: person, pet, object, what they hold),
//        <out-dir>/person.png (people only; all black when there is no person) and
//        <out-dir>/faces.json (per face: box [x, y, w, h] and the jaw line as points; pixels, top-left origin).
import Vision
import CoreImage
import ImageIO
import Foundation
import UniformTypeIdentifiers

let a = CommandLine.arguments
guard a.count == 3 else { FileHandle.standardError.write("usage: subject_mask.swift <photo> <out-dir>\n".data(using: .utf8)!); exit(64) }
let url = URL(fileURLWithPath: a[1]), out = URL(fileURLWithPath: a[2])
guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
  FileHandle.standardError.write("cannot read \(a[1])\n".data(using: .utf8)!); exit(66)
}
let W = cg.width, H = cg.height
let ctx = CIContext()
func save(_ ci: CIImage, _ name: String) {
  let scaled = ci.transformed(by: CGAffineTransform(scaleX: CGFloat(W) / ci.extent.width, y: CGFloat(H) / ci.extent.height))
  let g = ctx.createCGImage(scaled, from: CGRect(x: 0, y: 0, width: W, height: H), format: .L8, colorSpace: CGColorSpace(name: CGColorSpace.linearGray)!)!
  let d = CGImageDestinationCreateWithURL(out.appendingPathComponent(name) as CFURL, UTType.png.identifier as CFString, 1, nil)!
  CGImageDestinationAddImage(d, g, nil); CGImageDestinationFinalize(d)
}
let handler = VNImageRequestHandler(cgImage: cg, options: [:])
let fg = VNGenerateForegroundInstanceMaskRequest()
let person = VNGeneratePersonSegmentationRequest(); person.qualityLevel = .accurate; person.outputPixelFormat = kCVPixelFormatType_OneComponent8
let faces = VNDetectFaceLandmarksRequest()
try handler.perform([fg, person, faces])
if let o = fg.results?.first {
  let buf = try o.generateScaledMaskForImage(forInstances: o.allInstances, from: handler)
  save(CIImage(cvPixelBuffer: buf), "subject.png")
  print("subject instances: \(o.allInstances.count)")
} else { print("subject instances: 0") }
if let p = person.results?.first { save(CIImage(cvPixelBuffer: p.pixelBuffer), "person.png") }
let size = CGSize(width: W, height: H)
let found = (faces.results ?? []).map { f -> [String: Any] in
  let b = f.boundingBox
  let jaw = (f.landmarks?.faceContour?.pointsInImage(imageSize: size) ?? []).map { [Int($0.x), H - Int($0.y)] }
  return ["box": [Int(b.minX * CGFloat(W)), Int((1 - b.maxY) * CGFloat(H)), Int(b.width * CGFloat(W)), Int(b.height * CGFloat(H))], "jaw": jaw]
}
try JSONSerialization.data(withJSONObject: found).write(to: out.appendingPathComponent("faces.json"))
print("faces: \(found.count)")
