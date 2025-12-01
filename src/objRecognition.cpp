/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 * 
 * Purpose: Real-time 2D object recognition system.
 * Main entry point with video capture loop and keyboard command routing.
 * Supports two modes: real-time video mode and automated batch processing mode.
 */

 #include <opencv2/opencv.hpp>
 #include <iostream>
 #include "gui.h"
 #include "video_processor.h"
 #include "application_controller.h"
 #include "batch.h"
 #include "batch_utils.h"
 
 #define DATABASE_FILE "../data/object_db.csv"
 #define EVALUATION_FILE "../data/evaluation_results.csv"
 #define EIGENSPACE_PREFIX "../data/eigenspace"
 #define EMBEDDING_DB_FILE "../data/embedding_db.yml"
 
 /**
  * Prints keyboard controls to console on startup.
  * Provides quick reference for all available commands.
  */
 void printControls() {
   std::cout << "\nObject Recognition System Started" << std::endl;
   std::cout << "\nKeyboard Controls:" << std::endl;
   std::cout << "  Training & Classification:" << std::endl;
   std::cout << "    'n' - Train baseline (save features + embedding)" << std::endl;
   std::cout << "    'c' - Toggle baseline classification" << std::endl;
   std::cout << "    'b' - Build eigenspace from training images" << std::endl;
   std::cout << "    'T' - Train eigenspace (save embeddings)" << std::endl;
   std::cout << "    'E' - Toggle eigenspace classification" << std::endl;
   std::cout << "  Database & Analysis:" << std::endl;
   std::cout << "    'v' - Database management GUI" << std::endl;
   std::cout << "    'e' - Record evaluation result" << std::endl;
   std::cout << "    'x' - Show confusion matrix comparison" << std::endl;
   std::cout << "    'z' - Visualize embeddings in 2D" << std::endl;
   std::cout << "  Views:" << std::endl;
   std::cout << "    't' - Toggle threshold view" << std::endl;
   std::cout << "    'm' - Toggle morphology view" << std::endl;
   std::cout << "    'r' - Toggle regions view" << std::endl;
   std::cout << "    'o' - Toggle annotated view" << std::endl;
   std::cout << "    'f' - Toggle features view" << std::endl;
   std::cout << "    'w' - Toggle embed debug view" << std::endl;
   std::cout << "  Utilities:" << std::endl;
   std::cout << "    's' - Save all frames to screenshots/" << std::endl;
   std::cout << "    'p' - Print feature vectors" << std::endl;
   std::cout << "    'l' - Load static image" << std::endl;
   std::cout << "  Parameters:" << std::endl;
   std::cout << "    'a' - Toggle saturation enhancement" << std::endl;
   std::cout << "    'd' - Toggle dynamic threshold" << std::endl;
   std::cout << "    '+/-' - Adjust manual threshold" << std::endl;
   std::cout << "    '[/]' - Adjust closing size" << std::endl;
   std::cout << "    '{/}' - Adjust opening size" << std::endl;
   std::cout << "    '</>' - Adjust minimum area %" << std::endl;
   std::cout << "    'u/U' - Adjust unknown threshold" << std::endl;
   std::cout << "    'i/I' - Adjust eigenspace unknown threshold" << std::endl;
   std::cout << "    'y/Y' - Adjust softmax temperature" << std::endl;
   std::cout << "    'q' - Quit" << std::endl;
 }
 
 /**
  * Saves all video frames to screenshots/ subdirectory with timestamp.
  * Includes unified GUI screenshot plus all individual frame captures.
  * Always saves baseline and eigenspace views regardless of classifier state.
  * 
  * @param timestamp Timestamp string for filenames
  * @param unified_display Complete GUI screenshot
  * @param frame Original camera frame
  * @param processed Processed frame data structure
  * @param annotated Annotated visualization frame
  * @param features Features visualization frame
  * @param baseline Baseline classification frame
  * @param eigenspace Eigenspace classification frame
  */
 void saveAllFrames(const std::string &timestamp, cv::Mat &unified_display,
                    cv::Mat &frame, const ProcessedFrame &processed,
                    cv::Mat &annotated, cv::Mat &features,
                    cv::Mat &baseline, cv::Mat &eigenspace) {
   
   // Save all screenshots to screenshots/ subdirectory
   cv::imwrite("screenshots/unified_gui_" + timestamp + ".jpg", unified_display);
   cv::imwrite("screenshots/original_" + timestamp + ".jpg", frame);
   cv::imwrite("screenshots/threshold_" + timestamp + ".jpg", processed.thresholded);
   cv::imwrite("screenshots/cleaned_" + timestamp + ".jpg", processed.cleaned);
   cv::imwrite("screenshots/regions_" + timestamp + ".jpg", processed.region_map);
   cv::imwrite("screenshots/annotated_" + timestamp + ".jpg", annotated);
   cv::imwrite("screenshots/features_" + timestamp + ".jpg", features);
   cv::imwrite("screenshots/baseline_" + timestamp + ".jpg", baseline);
   cv::imwrite("screenshots/eigenspace_" + timestamp + ".jpg", eigenspace);
   
   std::cout << "Saved 9 frames to screenshots/ (timestamp: " << timestamp << ")" << std::endl;
 }
 
 /**
  * Handles static image loading via GUI dialog.
  * Allows user to enter file path and switch from camera to static image.
  * 
  * @param use_camera Output flag: set to false if image loaded successfully
  * @param static_frame Output: loaded image
  */
 void handleStaticImageLoad(bool &use_camera, cv::Mat &static_frame) {
   std::string image_path = "";
   cv::Mat input_dialog(150, 500, CV_8UC3, cv::Scalar(50, 50, 50));
   
   cv::namedWindow("Load Image", cv::WINDOW_AUTOSIZE);
   
   bool entering_path = true;
   while (entering_path) {
     input_dialog.setTo(cv::Scalar(50, 50, 50));
     
     // Draw dialog header
     cv::putText(input_dialog, "LOAD IMAGE", cv::Point(170, 35),
                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 200, 255), 2);
     
     cv::putText(input_dialog, "Enter image path:", cv::Point(20, 65),
                 cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
     
     // Draw text input box
     cv::rectangle(input_dialog, cv::Point(20, 75), cv::Point(480, 105),
                   cv::Scalar(70, 70, 70), -1);
     cv::rectangle(input_dialog, cv::Point(20, 75), cv::Point(480, 105),
                   cv::Scalar(150, 150, 150), 2);
     
     cv::putText(input_dialog, image_path, cv::Point(25, 93),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
     
     cv::putText(input_dialog, "ENTER - Load    ESC - Cancel", cv::Point(120, 130),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
     
     cv::imshow("Load Image", input_dialog);
     
     // Handle keyboard input
     int key = cv::waitKey(0);
     
     if (key == 27) {  // ESC
       entering_path = false;
     } else if (key == 13 || key == 10) {  // ENTER
       if (!image_path.empty()) {
         cv::Mat loaded = cv::imread(image_path);
         if (!loaded.empty()) {
           static_frame = loaded;
           use_camera = false;
         } else {
           showErrorDialog("Load Error", "Could not load image!", image_path);
         }
       } else {
         use_camera = true;
       }
       entering_path = false;
     } else if (key == 8 || key == 127) {  // BACKSPACE
       if (!image_path.empty()) image_path.pop_back();
     } else if (key >= 32 && key <= 126) {  // Printable characters
       if (image_path.length() < 200) image_path += (char)key;
     }
   }
   
   cv::destroyWindow("Load Image");
 }
 
 int main(int argc, char *argv[]) {
   // Check if batch processing mode requested
   if (argc > 1) {
     std::string folder_path = argv[1];
     return runBatchProcessing(folder_path);
   }
   
   // Create screenshots directory for real-time mode
   createDirectoryIfNotExists("screenshots");
   
   // Initialize video capture
   cv::VideoCapture capdev(3);
   if (!capdev.isOpened()) {
     std::cerr << "Unable to open video device" << std::endl;
     return -1;
   }
   
   cv::Size refS((int)capdev.get(cv::CAP_PROP_FRAME_WIDTH),
                 (int)capdev.get(cv::CAP_PROP_FRAME_HEIGHT));
   std::cout << "Video size: " << refS.width << " x " << refS.height << std::endl;
   
   printControls();
   
   // Create main window
   cv::namedWindow("Object Recognition System", cv::WINDOW_NORMAL);
   cv::resizeWindow("Object Recognition System", 1920, 1080);
   
   // Initialize processing components
   VideoProcessor processor;
   ApplicationController controller(DATABASE_FILE, EVALUATION_FILE, 
                                   EIGENSPACE_PREFIX, EMBEDDING_DB_FILE);
   UnifiedGUI gui(400, 360, 720);

   // Initialize processing parameters
   ProcessingParameters params;
   float unknown_threshold = 0.5f; // Baseline unknown threshold (distance-based)
   float eigenspace_unknown_threshold = 0.8f; // Eigenspace unknown threshold (confidence-based)
   double softmax_temperature = DEFAULT_SOFTMAX_TEMPERATURE;  // Eigenspace softmax temperature


   // View toggle flags
   bool show_threshold = true;
   bool show_cleaned = true;
   bool show_regions = true;
   bool show_annotated = true;
   bool show_features = true;
   bool show_embed_debug = true;

   
   // Video source control
   bool use_camera = true;
   cv::Mat static_frame;
   cv::Mat frame;
   
   // Main processing loop
   while (true) {
     // Acquire frame from camera or static image
     if (use_camera) {
       capdev >> frame;
       if (frame.empty()) break;
     } else {
       frame = static_frame.clone();
     }
     
     // Process frame through pipeline
     ProcessedFrame processed = processor.process(frame, params);
     
    // Generate visualization frames
    cv::Mat annotated = processor.createAnnotatedView(frame, processed.region_stats);
    cv::Mat features = processor.createFeaturesView(frame, processed.labels,
                                                    processed.region_stats,
                                                    processed.feature_vectors);
    
    // Prepare embedding debug view (shows rotated/extracted region)
    cv::Mat embedding_debug_view;
    if (!processed.embedding_debug_images.empty()) {
      embedding_debug_view = processed.embedding_debug_images[0];  // Show first region
    }
     
     cv::Mat baseline = controller.createBaselineView(frame, processed.region_stats,
                                                      processed.feature_vectors,
                                                      unknown_threshold);
     
     cv::Mat eigenspace = controller.createEigenspaceView(frame, processed.labels,
                                                          processed.region_stats,
                                                          eigenspace_unknown_threshold,
                                                          softmax_temperature);
     
     // Update GUI with all frames
     gui.setFeed("Original", frame, true);
     gui.setFeed("Thresholded", processed.thresholded, show_threshold);
     gui.setFeed("Cleaned", processed.cleaned, show_cleaned);
     gui.setFeed("Regions", processed.region_map, show_regions);
     gui.setFeed("Annotated", annotated, show_annotated);
     gui.setFeed("Features", features, show_features);
     gui.setFeed("Baseline", baseline, controller.isBaselineActive());
     gui.setFeed("Eigenspace", eigenspace, controller.isEigenspaceActive());
     gui.setFeed("Embed Debug", embedding_debug_view, show_embed_debug && !embedding_debug_view.empty());

     
     // Update GUI state
     GUIState gui_state;
     gui_state.show_threshold = show_threshold;
     gui_state.show_cleaned = show_cleaned;
     gui_state.show_regions = show_regions;
     gui_state.show_annotated = show_annotated;
     gui_state.show_features = show_features;
     gui_state.show_baseline = controller.isBaselineActive();
     gui_state.show_eigenspace = controller.isEigenspaceActive();
     gui_state.show_embed_debug = show_embed_debug;
     gui_state.classification_mode = controller.isBaselineActive();
     gui_state.eigenspace_classification_mode = controller.isEigenspaceActive();
     gui_state.use_saturation = params.use_saturation;
     gui_state.use_dynamic_threshold = params.use_dynamic_threshold;
     gui_state.manual_threshold = params.manual_threshold;
     gui_state.morph_close_size = params.morph_close_size;
     gui_state.morph_open_size = params.morph_open_size;
     gui_state.min_area_percent = params.min_area_percent;
     gui_state.unknown_threshold = unknown_threshold;
     gui_state.eigenspace_unknown_threshold = eigenspace_unknown_threshold;
     gui_state.softmax_temperature = softmax_temperature;
     gui_state.num_training_samples = controller.getTrainingSampleCount();
     gui_state.num_embeddings = controller.getEmbeddingCount();
     gui_state.eigenspace_built = controller.isEigenspaceBuilt();
     gui_state.num_regions_detected = processed.region_stats.size();
     gui_state.last_classified_label = controller.hasLastResult() ? 
                                       controller.getLastClassifiedLabel() : "";
     gui_state.last_distance = controller.hasLastResult() ? 
                              controller.getLastDistance() : 0.0;
     
     gui.updateState(gui_state);
     
     // Render and display unified GUI
     cv::Mat unified_display;
     gui.render(unified_display);
     cv::imshow("Object Recognition System", unified_display);
     
     // Handle keyboard input
     char key = cv::waitKey(10);
     if (key == 'q') {
       break;
     } else if (key == 't') {
       show_threshold = !show_threshold;
     } else if (key == 'm') {
       show_cleaned = !show_cleaned;
     } else if (key == 'r') {
       show_regions = !show_regions;
     } else if (key == 'o') {
       show_annotated = !show_annotated;
     } else if (key == 'f') {
       show_features = !show_features;
     } else if (key == 'w') {
       show_embed_debug = !show_embed_debug;
     } else if (key == 'p') {
       // Print feature vectors to console
       std::cout << "\n========== FEATURE VECTORS ==========" << std::endl;
       for (size_t i = 0; i < processed.feature_vectors.size(); i++) {
         printFeatureVector(processed.feature_vectors[i], 
                           "Region " + std::to_string(i + 1));
       }
       std::cout << "====================================\n" << std::endl;
     } else if (key == 'n') {
       controller.handleBaselineTraining(frame, processed.labels,
                                        processed.region_stats,
                                        processed.feature_vectors);
     } else if (key == 'T') {
       controller.handleEigenspaceTraining(frame, processed.labels,
                                          processed.region_stats);
     } else if (key == 'c') {
       controller.toggleBaselineClassification();
     } else if (key == 'E') {
       controller.toggleEigenspaceClassification();
     } else if (key == 'e') {
       controller.handleEvaluation();
     } else if (key == 'v') {
       controller.handleDatabaseManagement();
     } else if (key == 'x') {
       controller.handleConfusionMatrixComparison();
     } else if (key == 'b') {
       controller.buildEigenspaceFromDatabase();
     } else if (key == 'z') {
       controller.visualizeEmbeddings();
     } else if (key == 's') {
       std::string timestamp = getTimestamp();
       saveAllFrames(timestamp, unified_display, frame, processed,
                    annotated, features, baseline, eigenspace);
     } else if (key == 'l') {
       handleStaticImageLoad(use_camera, static_frame);
     } else if (key == 'a') {
       params.use_saturation = !params.use_saturation;
     } else if (key == 'd') {
       params.use_dynamic_threshold = !params.use_dynamic_threshold;
     } else if (key == '+' || key == '=') {
       params.manual_threshold = std::min(255, params.manual_threshold + 5);
     } else if (key == '-' || key == '_') {
       params.manual_threshold = std::max(0, params.manual_threshold - 5);
     } else if (key == '[') {
       params.morph_close_size = std::max(0, params.morph_close_size - 1);
     } else if (key == ']') {
       params.morph_close_size = std::min(21, params.morph_close_size + 1);
     } else if (key == '{') {
       params.morph_open_size = std::max(0, params.morph_open_size - 1);
     } else if (key == '}') {
       params.morph_open_size = std::min(21, params.morph_open_size + 1);
     } else if (key == '<' || key == ',') {
       params.min_area_percent = std::max(0.1f, params.min_area_percent - 0.1f);
     } else if (key == '>' || key == '.') {
       params.min_area_percent = std::min(10.0f, params.min_area_percent + 0.1f);
     } else if (key == 'u') {
       unknown_threshold = std::max(0.5f, unknown_threshold - 0.1f);
     } else if (key == 'U') {
       unknown_threshold = std::min(5.0f, unknown_threshold + 0.1f);
     } else if (key == 'i') {
       eigenspace_unknown_threshold = std::max(0.1f, eigenspace_unknown_threshold - 0.05f);
     } else if (key == 'I') {
       eigenspace_unknown_threshold =
           std::min(0.9f, eigenspace_unknown_threshold + 0.05f);
     } else if (key == 'y') {
       softmax_temperature = std::max(100.0, softmax_temperature - 100.0);
     } else if (key == 'Y') {
       softmax_temperature = std::min(10000.0, softmax_temperature + 100.0);
     }
   }
   
   cv::destroyAllWindows();
   std::cout << "Terminating" << std::endl;
   return 0;
 }