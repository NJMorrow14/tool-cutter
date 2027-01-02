import SwiftUI
import UIKit

/// One finger corrects, two fingers pan or zoom. All geometry is in original
/// working-image pixels, including the magnified view beside the fingertip.
struct OutlineEditorView: UIViewRepresentable {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let image: CGImage?
    let ring: [CGPoint]?
    let busy: Bool
    let fitRequest: Int
    let showOutline: Bool
    let picking: Bool
    let subjectID: UUID?
    var onStroke: ([CGPoint]) -> Void
    var onTap: (CGPoint) -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> EditorScrollView {
        let v = EditorScrollView()
        context.coordinator.install(in: v)
        return v
    }

    func updateUIView(_ v: EditorScrollView, context: Context) {
        context.coordinator.parent = self
        context.coordinator.update(image: image, ring: ring, busy: busy)
    }

    final class EditorScrollView: UIScrollView {
        var onLayout: (() -> Void)?
        override func layoutSubviews() { super.layoutSubviews(); onLayout?() }
    }

    /// Redraw just the image and paths under the finger, never a screenshot of
    /// the scroll view (which would also magnify the loupe and controls).
    final class Loupe: UIView {
        var photo: UIImage?
        var point = CGPoint.zero
        var scale: CGFloat = 1
        var ringPath: CGPath?
        var strokePath: CGPath?

        override func draw(_ rect: CGRect) {
            guard let ctx = UIGraphicsGetCurrentContext(), let photo else { return }
            ctx.saveGState()
            ctx.translateBy(x: bounds.midX, y: bounds.midY)
            ctx.scaleBy(x: scale, y: scale)
            ctx.translateBy(x: -point.x, y: -point.y)
            photo.draw(at: .zero)
            ctx.setLineJoin(.round)
            ctx.setLineWidth(2 / scale)
            if let ringPath { ctx.setStrokeColor(UIColor.systemOrange.cgColor); ctx.addPath(ringPath); ctx.strokePath() }
            if let strokePath { ctx.setStrokeColor(UIColor.white.cgColor); ctx.addPath(strokePath); ctx.strokePath() }
            ctx.restoreGState()
            let marker = CGRect(x: bounds.midX - 4, y: bounds.midY - 4, width: 8, height: 8)
            ctx.setStrokeColor(UIColor.black.cgColor); ctx.setLineWidth(3); ctx.strokeEllipse(in: marker)
            ctx.setStrokeColor(UIColor.white.cgColor); ctx.setLineWidth(1.5); ctx.strokeEllipse(in: marker)
        }
    }

    final class Coordinator: NSObject, UIScrollViewDelegate, UIGestureRecognizerDelegate {
        var parent: OutlineEditorView
        private weak var scroll: EditorScrollView?
        private let content = UIView()
        private let imageView = UIImageView()
        private let fillLayer = CAShapeLayer()
        private let outlineLayer = CAShapeLayer()
        private let dashes = CAShapeLayer()
        private var dashZoom: CGFloat?
        private var wasPicking = false
        private var subjectID: UUID?
        private let strokeLayer = CAShapeLayer()
        private var currentImage: CGImage?
        private var imageSize: CGSize = .zero
        private var stroke: [CGPoint] = []
        private var strokeScreenLength: CGFloat = 0
        private var lastBoundsSize: CGSize = .zero
        private var strokePan: UIPanGestureRecognizer!
        private var lastRing: [CGPoint]?
        private var pulsing = false
        private let loupe = Loupe(frame: CGRect(x: 0, y: 0, width: 124, height: 124))
        private var didFocus = false
        private var lastFit = 0

        init(_ p: OutlineEditorView) { parent = p }

        func install(in v: EditorScrollView) {
            scroll = v
            v.delegate = self
            v.backgroundColor = .black
            v.showsHorizontalScrollIndicator = false
            v.showsVerticalScrollIndicator = false
            v.contentInsetAdjustmentBehavior = .never
            v.bouncesZoom = true
            v.delaysContentTouches = false
            v.panGestureRecognizer.minimumNumberOfTouches = 2          // one finger draws, two pan
            v.onLayout = { [weak self] in self?.layoutChanged() }
            v.addSubview(content)
            loupe.isHidden = true
            loupe.isUserInteractionEnabled = false
            loupe.backgroundColor = .black
            loupe.clipsToBounds = true
            loupe.layer.cornerRadius = 62
            loupe.layer.borderWidth = 2
            loupe.layer.borderColor = UIColor.white.cgColor
            v.addSubview(loupe)
            imageView.contentMode = .scaleToFill
            content.addSubview(imageView)
            let orange = UIColor(red: 0xf2 / 255, green: 0x6a / 255, blue: 0x1b / 255, alpha: 1)
            fillLayer.fillColor = orange.withAlphaComponent(0.11).cgColor
            fillLayer.strokeColor = nil
            outlineLayer.fillColor = nil
            outlineLayer.strokeColor = orange.cgColor
            outlineLayer.lineJoin = .round
            outlineLayer.shadowColor = UIColor.black.cgColor
            outlineLayer.shadowOpacity = 0.85
            outlineLayer.shadowOffset = .zero
            dashes.fillColor = nil
            dashes.strokeColor = UIColor.white.cgColor
            dashes.lineJoin = .round
            strokeLayer.fillColor = nil
            strokeLayer.strokeColor = UIColor.white.cgColor
            strokeLayer.lineCap = .round
            strokeLayer.lineJoin = .round
            strokeLayer.shadowColor = UIColor.black.cgColor
            strokeLayer.shadowOpacity = 0.6
            strokeLayer.shadowRadius = 1
            strokeLayer.shadowOffset = .zero
            for l in [fillLayer, outlineLayer, dashes, strokeLayer] { content.layer.addSublayer(l) }

            strokePan = UIPanGestureRecognizer(target: self, action: #selector(handleStroke(_:)))
            strokePan.maximumNumberOfTouches = 1
            strokePan.delegate = self
            content.addGestureRecognizer(strokePan)
            let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap(_:)))
            tap.numberOfTouchesRequired = 1
            content.addGestureRecognizer(tap)
            v.panGestureRecognizer.addTarget(self, action: #selector(handlePinch(_:)))
            v.pinchGestureRecognizer?.addTarget(self, action: #selector(handlePinch(_:)))
        }

        func update(image: CGImage?, ring: [CGPoint]?, busy: Bool) {
            if image !== currentImage {
                currentImage = image
                clearStroke()
                fillLayer.path = nil
                outlineLayer.path = nil
                dashes.path = nil
                lastRing = nil
                didFocus = false
                if let image {
                    imageSize = CGSize(width: image.width, height: image.height)
                    imageView.image = UIImage(cgImage: image)
                } else {
                    imageSize = .zero
                    imageView.image = nil
                }
                lastBoundsSize = .zero                                 // force a fresh fit
                layoutChanged()
            }
            if busy { clearStroke() }
            fillLayer.isHidden = !parent.showOutline
            outlineLayer.isHidden = !parent.showOutline
            dashes.isHidden = !parent.showOutline
            if ring != lastRing {
                lastRing = ring
                let path = CGMutablePath()
                if let ring, ring.count >= 3 { path.addLines(between: ring); path.closeSubpath() }
                CATransaction.begin(); CATransaction.setDisableActions(true)
                fillLayer.path = path
                outlineLayer.path = path
                dashes.path = path
                CATransaction.commit()
            }
            let changedSubject = subjectID != parent.subjectID
            subjectID = parent.subjectID
            if parent.picking && !wasPicking, let v = scroll {
                v.setZoomScale(v.minimumZoomScale, animated: false)
            } else if changedSubject || (wasPicking && !parent.picking) {
                if ring == nil, let v = scroll { v.setZoomScale(v.minimumZoomScale, animated: false) }
                else { focusTool() }
            } else if lastFit != parent.fitRequest {
                lastFit = parent.fitRequest
                if let v = scroll, v.zoomScale > v.minimumZoomScale * 1.02 {
                    v.setZoomScale(v.minimumZoomScale, animated: true)
                } else { focusTool() }
            } else if !didFocus { focusTool() }
            wasPicking = parent.picking
            setPulsing(busy && !parent.reduceMotion)
            updateDashes()
        }

        private func setPulsing(_ on: Bool) {
            guard on != pulsing else { return }
            pulsing = on
            if on {
                let a = CABasicAnimation(keyPath: "opacity")
                a.fromValue = 1; a.toValue = 0.25; a.duration = 0.35
                a.autoreverses = true; a.repeatCount = .infinity
                outlineLayer.add(a, forKey: "busy"); fillLayer.add(a, forKey: "busy")
            } else {
                outlineLayer.removeAnimation(forKey: "busy"); fillLayer.removeAnimation(forKey: "busy")
            }
        }

        // MARK: zoom / layout

        private func layoutChanged() {
            guard let v = scroll, imageSize.width > 0, v.bounds.width > 0, v.bounds.height > 0 else { return }
            if v.bounds.size != lastBoundsSize {
                lastBoundsSize = v.bounds.size
                let fit = min(v.bounds.width / imageSize.width, v.bounds.height / imageSize.height)
                v.minimumZoomScale = fit
                v.maximumZoomScale = max(fit, 6)
                v.zoomScale = 1
                content.frame = CGRect(origin: .zero, size: imageSize)
                imageView.frame = content.bounds
                for l in [fillLayer, outlineLayer, dashes, strokeLayer] { l.frame = content.bounds }
                v.contentSize = imageSize
                v.zoomScale = fit
                focusTool()
            }
            centre()
            updateLineWidths()
        }

        private func focusTool() {
            guard let v = scroll, let ring = lastRing, !ring.isEmpty, v.bounds.width > 0,
                  v.bounds.height > 0, imageSize.width > 0 else { return }
            didFocus = true
            let rect = OutlineEngine.boundingBox(ring)
            let margin = max(12, max(rect.width, rect.height) * 0.09)
            v.zoom(to: rect.insetBy(dx: -margin, dy: -margin), animated: false)
        }

        func viewForZooming(in scrollView: UIScrollView) -> UIView? { content }
        func scrollViewDidZoom(_ scrollView: UIScrollView) { centre(); updateLineWidths() }

        private func centre() {
            guard let v = scroll else { return }
            let dx = max(0, (v.bounds.width - v.contentSize.width) / 2), dy = max(0, (v.bounds.height - v.contentSize.height) / 2)
            v.contentInset = UIEdgeInsets(top: dy, left: dx, bottom: dy, right: dx)
        }

        /// Constant ON-SCREEN widths: the layers live in image pixels, so divide by the zoom.
        private func updateLineWidths() {
            guard let z = scroll?.zoomScale, z > 0 else { return }
            CATransaction.begin(); CATransaction.setDisableActions(true)
            outlineLayer.lineWidth = 3.5 / z
            outlineLayer.shadowRadius = 1.5 / z
            strokeLayer.lineWidth = 3 / z
            strokeLayer.shadowRadius = 1
            CATransaction.commit()
            updateDashes()
        }

        /// Only the dash phase moves. The measured path and its orange edge stay fixed.
        private func updateDashes() {
            guard let z = scroll?.zoomScale, z > 0 else { return }
            let animate = parent.showOutline && !parent.reduceMotion && lastRing != nil
            guard z != dashZoom || animate != (dashes.animation(forKey: "march") != nil) else { return }
            dashZoom = z
            CATransaction.begin(); CATransaction.setDisableActions(true)
            dashes.lineWidth = 2 / z
            dashes.lineDashPattern = [NSNumber(value: Double(7 / z)), NSNumber(value: Double(9 / z))]
            dashes.removeAnimation(forKey: "march")
            if animate {
                let move = CABasicAnimation(keyPath: "lineDashPhase")
                move.fromValue = 0
                move.toValue = -16 / z
                move.duration = 0.8
                move.repeatCount = .infinity
                dashes.add(move, forKey: "march")
            }
            CATransaction.commit()
        }

        // MARK: gestures

        @objc private func handleStroke(_ g: UIPanGestureRecognizer) {
            guard !parent.busy, !parent.picking, parent.showOutline, let v = scroll, !v.isZooming,
                  g.numberOfTouches <= 1 else { clearStroke(); return }
            let raw = g.location(in: content)
            let p = CGPoint(x: min(imageSize.width, max(0, raw.x)), y: min(imageSize.height, max(0, raw.y)))
            switch g.state {
            case .began:
                // the pan is recognised only after ~10 pt of movement: put back where the finger came down
                let t = g.translation(in: content)
                let start = CGPoint(x: min(imageSize.width, max(0, raw.x - t.x)),
                                    y: min(imageSize.height, max(0, raw.y - t.y)))
                stroke = [start, p]
                strokeScreenLength = hypot(t.x, t.y) * (scroll?.zoomScale ?? 1)
            case .changed:
                guard !stroke.isEmpty else { return }
                if let last = stroke.last {
                    let z = scroll?.zoomScale ?? 1
                    let d = hypot(p.x - last.x, p.y - last.y)
                    if d * z < 1.5 { return }                           // < 1.5 screen points: not worth a vertex
                    strokeScreenLength += d * z
                }
                stroke.append(p)
            case .ended:
                guard !stroke.isEmpty else { return }
                if stroke.last != p { stroke.append(p) }
                let s = stroke
                let long = strokeScreenLength >= 10
                clearStroke()
                if long && s.count >= 2 { parent.onStroke(s) }
                return
            default:
                clearStroke()
                return
            }
            let path = CGMutablePath(); path.addLines(between: stroke)
            CATransaction.begin(); CATransaction.setDisableActions(true)
            strokeLayer.path = path
            CATransaction.commit()
            let finger = g.location(in: v)
            let y = finger.y - v.bounds.minY > 166 ? v.bounds.minY + 74 : v.bounds.maxY - 74
            loupe.center = CGPoint(x: min(v.bounds.maxX - 72, max(v.bounds.minX + 72, finger.x)), y: y)
            loupe.photo = imageView.image
            loupe.scale = v.zoomScale * 2.5
            loupe.point = p
            loupe.ringPath = outlineLayer.path
            loupe.strokePath = path
            loupe.isHidden = false
            loupe.setNeedsDisplay()
        }

        private func clearStroke() {
            stroke = []
            loupe.isHidden = true
            loupe.photo = nil
            CATransaction.begin(); CATransaction.setDisableActions(true)
            strokeLayer.path = nil
            CATransaction.commit()
        }

        /// A second finger landing turns the gesture into a zoom: drop the stroke the first finger had started.
        private func cancelStroke() {
            clearStroke()
            strokePan.isEnabled = false
            strokePan.isEnabled = true
        }

        @objc private func handlePinch(_ g: UIGestureRecognizer) {
            if g.state == .began, !stroke.isEmpty { cancelStroke() }
        }

        @objc private func handleTap(_ g: UITapGestureRecognizer) {
            guard g.state == .ended, !parent.busy, parent.showOutline else { return }
            parent.onTap(g.location(in: content))
        }

        func gestureRecognizer(_ g: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
            g === strokePan && (other === scroll?.pinchGestureRecognizer || other === scroll?.panGestureRecognizer)
        }
    }
}
