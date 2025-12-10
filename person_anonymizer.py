from ultralytics import YOLO
import cv2
import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import click


class PersonAnonymizer:
    """Handles person detection and anonymization in video frames."""
    
    # Strength scaling constants
    PIXEL_SIZE_MIN = 5
    PIXEL_SIZE_MAX = 50
    BLUR_STRENGTH_MIN = 11
    BLUR_STRENGTH_MAX = 101
    
    def __init__(
        self,
        anon_method,
        model_path,
        confidence_threshold,
        strength,
        show_boxes,
        show_info
    ):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.anon_method = anon_method
        self.strength = strength
        self.show_boxes = show_boxes
        self.show_info = show_info
        
        # Calculate actual values from strength
        self.pixel_size = self._scale_value(
            strength, self.PIXEL_SIZE_MIN, self.PIXEL_SIZE_MAX
        )
        self.blur_strength = self._scale_value(
            strength, self.BLUR_STRENGTH_MIN, self.BLUR_STRENGTH_MAX, ensure_odd=True
        )
        
        self.cap = None
        self.current_frame = None
        self.person_count = 0
        self.fps_value = 0
    
    @staticmethod
    def _scale_value(strength, min_val, max_val, ensure_odd=False):
        """Scale strength (0-10) to a value range."""
        value = int(min_val + (max_val - min_val) * (strength / 10))
        if ensure_odd and value % 2 == 0:
            value += 1
        return value
    
    @staticmethod
    def pixelize_region(image, x1, y1, x2, y2, pixel_size=20):
        """Apply pixelization to a specific region of the image."""
        region = image[y1:y2, x1:x2]
        height, width = region.shape[:2]
        
        if height == 0 or width == 0:
            return region
        
        temp_height = max(1, height // pixel_size)
        temp_width = max(1, width // pixel_size)
        
        temp = cv2.resize(region, (temp_width, temp_height), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(temp, (width, height), interpolation=cv2.INTER_NEAREST)
    
    @staticmethod
    def blur_region(image, x1, y1, x2, y2, blur_strength=51):
        """Apply blur to a specific region of the image."""
        region = image[y1:y2, x1:x2]
        
        if region.size == 0:
            return region
        
        if blur_strength % 2 == 0:
            blur_strength += 1
        
        return cv2.GaussianBlur(region, (blur_strength, blur_strength), 0)
    
    @staticmethod
    def black_region(image, x1, y1, x2, y2):
        """Return a black region."""
        region = image[y1:y2, x1:x2]
        return region * 0

    def _get_anonymized_region(self, frame, x1, y1, x2, y2):
        """Get anonymized region based on selected method."""
        if self.anon_method == 'pixel':
            return self.pixelize_region(frame, x1, y1, x2, y2, self.pixel_size)
        elif self.anon_method == 'blur':
            return self.blur_region(frame, x1, y1, x2, y2, self.blur_strength)
        elif self.anon_method == 'black':
            return self.black_region(frame, x1, y1, x2, y2)
        else:
            raise ValueError(f"Unknown anonymization method: {self.anon_method}")
        
    def open_video_source(self, source=0):
        """Open video source (camera index or file path)."""
        self.cap = cv2.VideoCapture(source)
        return self.cap.isOpened()
    
    def close_video_source(self):
        """Release the video capture device."""
        if self.cap:
            self.cap.release()
    
    def process_frame(self):
        """Process one frame and return anonymized result."""
        success, frame = self.cap.read()
        if not success:
            return None
        
        start = time.perf_counter()
        results = self.model.predict(frame, verbose=False, show=False, save=False)
        self.fps_value = 1 / (time.perf_counter() - start)
        
        anonymized_frame = frame.copy()
        self.person_count = 0
        
        if results[0].boxes is not None:
            self._process_detections(results[0].boxes, frame, anonymized_frame)
        
        if self.show_info:
            self._draw_info(anonymized_frame)

        self.current_frame = cv2.cvtColor(anonymized_frame, cv2.COLOR_BGR2RGB)
        return self.current_frame
    
    def _process_detections(self, boxes, frame, anonymized_frame):
        """Process detected objects and anonymize persons."""
        for box, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
            if int(cls) == 0 and conf > self.confidence_threshold:
                self.person_count += 1
                self._anonymize_person(box, frame, anonymized_frame, conf)
    
    def _anonymize_person(self, box, frame, anonymized_frame, confidence):
        """Anonymize a single detected person."""
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        if (x2 - x1) > 0 and (y2 - y1) > 0:
            anonymized_region = self._get_anonymized_region(anonymized_frame, x1, y1, x2, y2)
            anonymized_frame[y1:y2, x1:x2] = anonymized_region
            
            if self.show_boxes:
                cv2.rectangle(anonymized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(anonymized_frame, f"Person {confidence:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    def _draw_info(self, frame):
        """Draw FPS and person count on frame."""
        cv2.putText(frame, f"FPS: {self.fps_value:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Persons: {self.person_count}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Method: {self.anon_method} (strength: {self.strength})", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


@click.command()
@click.option(
    '-m', '--method',
    type=click.Choice(['pixel', 'blur', 'black'], case_sensitive=False),
    default='pixel',
    help='Anonymization method'
)
@click.option(
    '-st', '--strength',
    type=click.IntRange(0, 10),
    default=5,
    show_default=True,
    help='Anonymization strength (0=subtle, 10=maximum)'
)
@click.option(
    '--model',
    type=click.Path(),
    default='yolo11n-seg.pt',
    show_default=True,
    help='Path to YOLO model'
)
@click.option(
    '-c', '--confidence',
    type=click.FloatRange(0.0, 1.0),
    default=0.5,
    show_default=True,
    help='Detection confidence threshold'
)
@click.option(
    '--camera',
    type=int,
    default=0,
    show_default=True,
    help='Camera index'
)
@click.option(
    '-s', '--source',
    type=click.Path(exists=True),
    default=None,
    help='Video file path (overrides camera)'
)
@click.option(
    '--no-boxes',
    is_flag=True,
    default=False,
    help='Hide bounding boxes and labels'
)
@click.option(
    '--no-info',
    is_flag=True,
    default=False,
    help='Hide FPS and person count overlay'
)
def main(method, strength, model, confidence, camera, source, no_boxes, no_info):
    """Person Anonymizer - Detect and anonymize people in video."""
    
    click.echo(f"🤖 Loading YOLO model: {model}")
    anonymizer = PersonAnonymizer(
        model_path=model,
        confidence_threshold=confidence,
        anon_method=method,
        strength=strength,
        show_boxes=not no_boxes,
        show_info=not no_info
    )
    
    video_source = source if source else camera
    source_name = source if source else f"Camera {camera}"
    
    click.echo(f"📹 Opening video source: {source_name}")
    if not anonymizer.open_video_source(video_source):
        click.echo(f"❌ Error: Could not open {source_name}", err=True)
        return
    
    click.echo(f"🎭 Anonymization method: {method}")
    click.echo(f"💪 Strength: {strength}/10 (pixel_size={anonymizer.pixel_size}, blur_kernel={anonymizer.blur_strength})")
    click.echo("🚀 Setting up matplotlib display...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.axis('off')
    
    initial_frame = anonymizer.process_frame()
    if initial_frame is None:
        click.echo("❌ Could not capture initial frame", err=True)
        anonymizer.close_video_source()
        return
    
    im = ax.imshow(initial_frame)
    
    def animate(_):
        processed_frame = anonymizer.process_frame()
        if processed_frame is not None:
            im.set_array(processed_frame)
            ax.set_title(f'Live Feed - FPS: {anonymizer.fps_value:.1f} - Persons: {anonymizer.person_count}')
        return [im]
    
    click.echo("✅ Starting live display... (Close the window to stop)")
    ani = animation.FuncAnimation(fig, animate, interval=50, blit=False, cache_frame_data=False)
    
    try:
        plt.show()
    except KeyboardInterrupt:
        click.echo("\n🛑 Stopping...")
    finally:
        anonymizer.close_video_source()
        plt.close('all')
        click.echo("✅ Display closed!")


if __name__ == "__main__":
    main()