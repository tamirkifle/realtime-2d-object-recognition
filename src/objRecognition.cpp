/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 * 
 * Purpose: Real-time 2D object recognition system.
 * Captures video, applies thresholding, morphological filtering,
 * segmentation, feature extraction, and classification.
 * 
 * Usage:
 *   ./objRecognition              - Real-time video mode
 *   ./objRecognition <folder>     - Batch processing mode
 * 
 * Batch Mode:
 *   <folder> should contain train/ and test/ subdirectories
 *   Image filenames should be: <label><digits>.<ext>
 *   Example: key01.png, scissors02.jpg
 * 
 * Controls (Real-time mode):
 *   'q' - Quit
 *   't' - Toggle threshold view
 *   'm' - Toggle morphology (cleaned) view
 *   'r' - Toggle regions view
 *   'o' - Toggle annotated (overlay) view
 *   'f' - Toggle features view (axis, oriented bbox)
 *   'i' - Toggle region info on annotated view
 *   'p' - Print feature vectors for all regions
 *   'n' - Training mode (save labeled features to database)
 *   'c' - Toggle classification mode (baseline)
 *   'e' - Evaluation mode (record true label for confusion matrix)
 *   'v' - Open database management GUI
 *   'x' - Generate and show confusion matrix comparison (side-by-side GUI)
 *   'b' - Build eigenspace from training database
 *   'T' - Training mode for eigenspace (save embeddings)
 *   'E' - Toggle eigenspace classification mode
 *   's' - Save current frame (all views)
 *   'a' - Toggle saturation enhancement
 *   '+/-' - Adjust manual threshold
 *   'd' - Toggle dynamic threshold
 *   '[/]' - Adjust morphology closing size
 *   '{/}' - Adjust morphology opening size
 *   '</>' - Adjust minimum region area
 *   'u/U' - Decrease/increase unknown object threshold
 */

 #include <opencv2/opencv.hpp>
 #include <iostream>
 #include <string>
 #include <ctime>
 #include <iomanip>
 #include <sstream>
#include "gui.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include "features.h"
 #include "database.h"
 #include "recognition.h"
 #include "evaluation.h"
 #include "eigenspace.h"
 #include "batch.h"
 #include "embedding_viz.h"

 #define DATABASE_FILE "../data/object_db.csv"
 #define EVALUATION_FILE "../data/evaluation_results.csv"
 #define EIGENSPACE_PREFIX "../data/eigenspace"
 #define EMBEDDING_DB_FILE "../data/embedding_db.yml"
 
 std::string getTimestamp() {
   auto now = std::time(nullptr);
   auto tm = *std::localtime(&now);
   std::ostringstream oss;
   oss << std::put_time(&tm, "%Y%m%d_%H%M%S");
   return oss.str();
 }
 
 int main(int argc, char *argv[]) {
   if (argc > 1) {
     std::string folder_path = argv[1];
     std::cout << "\n========================================" << std::endl;
     std::cout << "  BATCH PROCESSING MODE" << std::endl;
     std::cout << "========================================" << std::endl;
     std::cout << "Folder: " << folder_path << std::endl;
     
     int status = runBatchProcessing(folder_path);
     
     if (status == 0) {
       std::cout << "\nBatch processing completed successfully!" << std::endl;
       return 0;
     } else {
       std::cerr << "\nBatch processing failed!" << std::endl;
       return -1;
     }
   }
   
   cv::VideoCapture *capdev;
   int camera_id = 3;
   bool use_camera = true;
   cv::Mat static_frame;
 
   capdev = new cv::VideoCapture(camera_id);
   if (!capdev->isOpened()) {
     std::cerr << "Unable to open video device" << std::endl;
     return -1;
   }
 
   cv::Size refS((int)capdev->get(cv::CAP_PROP_FRAME_WIDTH),
                 (int)capdev->get(cv::CAP_PROP_FRAME_HEIGHT));
   std::cout << "Video size: " << refS.width << " x " << refS.height << std::endl;
 
   cv::namedWindow("Object Recognition System", cv::WINDOW_NORMAL);
   cv::resizeWindow("Object Recognition System", 1560, 720);
 
   cv::Mat frame;
   bool show_threshold = true;
   bool show_cleaned = true;
   bool show_regions = true;
   bool show_annotated = true;
   bool show_features = true;
   bool show_baseline = false;
   bool show_eigenspace = false;
   bool classification_mode = false;
   bool eigenspace_classification_mode = false;
   bool use_saturation = false;
   bool use_dynamic = true;
   int manual_threshold = 128;
   int morph_close_size = 5;
   int morph_open_size = 3;
   float min_area_percent = 0.5;
   float unknown_threshold = 1.5;
   bool show_embedding_debug = false;
   
   std::map<int, std::pair<cv::Point, cv::Vec3b>> color_memory;
   std::vector<LabeledFeature> database;
   std::vector<double> std_devs;
   std::vector<EvaluationResult> evaluation_results;
   ClassificationResult last_result;
   bool has_last_result = false;
   
   EigenspaceData eigenspace;
   std::vector<EmbeddingFeature> embedding_database;
   bool eigenspace_built = false;
   
   UnifiedGUI gui(320, 240, 600);
 
   std::cout << "Object Recognition System Started" << std::endl;
   std::cout << "\nKeyboard Controls (also shown in GUI left panel):" << std::endl;
   std::cout << "  'q' - Quit" << std::endl;
   std::cout << "  't' - Toggle threshold view" << std::endl;
   std::cout << "  'm' - Toggle morphology (cleaned) view" << std::endl;
   std::cout << "  'r' - Toggle regions view" << std::endl;
   std::cout << "  'o' - Toggle annotated view" << std::endl;
   std::cout << "  'f' - Toggle features view" << std::endl;
   std::cout << "  'i' - Toggle region info overlay on annotated view" << std::endl;
   std::cout << "  'p' - Print feature vectors" << std::endl;
   std::cout << "  'n' - Training mode (save labeled features)" << std::endl;
   std::cout << "  'c' - Toggle classification mode" << std::endl;
   std::cout << "  'e' - Evaluation mode (record classification result)" << std::endl;
   std::cout << "  'v' - Open database management GUI" << std::endl;
   std::cout << "  'x' - Compare confusion matrices (side-by-side GUI)" << std::endl;
   std::cout << "  'b' - Build eigenspace from training images" << std::endl;
   std::cout << "  'T' - Training mode for eigenspace (save embeddings)" << std::endl;
   std::cout << "  'E' - Toggle eigenspace classification mode" << std::endl;
   std::cout << "  'l' - Load static image from file" << std::endl;
   std::cout << "  'w' - Toggle embedding debug window" << std::endl;
   std::cout << "  's' - Save all frames" << std::endl;
   std::cout << "  'a' - Toggle saturation enhancement" << std::endl;
   std::cout << "  'd' - Toggle dynamic threshold" << std::endl;
   std::cout << "  'z' - Visualize embeddings in 2D space" << std::endl;
   std::cout << "  '+'/'-' - Adjust manual threshold" << std::endl;
   std::cout << "  '['/']' - Adjust closing size (fill holes)" << std::endl;
   std::cout << "  '{'/'}' - Adjust opening size (remove noise)" << std::endl;
   std::cout << "  '<'/'>' - Adjust minimum region area %" << std::endl;
   std::cout << "  'u'/'U' - Adjust unknown object threshold" << std::endl;
   std::cout << "\nUnified GUI active - all views in single window!" << std::endl;
   
   if (!databaseExists(DATABASE_FILE)) {
     createDatabase(DATABASE_FILE);
   } else {
     std::cout << "\nUsing existing database: " << DATABASE_FILE << std::endl;
     int count = readDatabase(DATABASE_FILE, database);
     if (count > 0) {
       computeStandardDeviations(database, std_devs);
       std::cout << "Loaded " << count << " training samples" << std::endl;
     }
   }
 
   while (true) {
     if (use_camera) {
       *capdev >> frame;
       if (frame.empty()) {
         std::cerr << "Empty frame" << std::endl;
         break;
       }
     } else {
       frame = static_frame.clone();
     }
 
     cv::Mat thresholded;
     int threshold_used = use_dynamic ? -1 : manual_threshold;
     thresholdPipeline(frame, thresholded, use_saturation, threshold_used);
 
     cv::Mat cleaned;
     morphCleanup(thresholded, cleaned, morph_close_size, morph_open_size);
 
     cv::Mat labels, stats, centroids;
     int num_regions = connectedComponents(cleaned, labels, stats, centroids);
 
     int total_pixels = frame.rows * frame.cols;
     int min_region_area = static_cast<int>(total_pixels * min_area_percent / 100.0);
 
     std::vector<int> valid_labels;
     filterRegionsByArea(labels, stats, min_region_area, valid_labels);
 
     std::vector<RegionStats> region_stats;
     extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
 
     cv::Mat region_map;
     createColoredRegionMap(labels, valid_labels, region_map, &region_stats, &color_memory);
 
     cv::Mat features_frame = frame.clone();
     std::vector<FeatureVector> feature_vectors;
     std::vector<cv::Mat> prepared_embeddings;
     std::vector<cv::Mat> background_removed_frames;
     
     for (const auto &rs : region_stats) {
       cv::Moments moments = computeCentralMoments(labels, rs.label);
       double angle = computeOrientationAngle(moments);
       cv::RotatedRect obb = computeOrientedBoundingBox(labels, rs.label, rs.centroid, angle);
       
       drawOrientationAxis(features_frame, rs.centroid, angle, 50);
       drawOrientedBoundingBox(features_frame, obb);
       
       FeatureVector fv;
       extractFeatures(labels, rs.label, rs.bbox, rs.centroid, rs.area, fv);
       feature_vectors.push_back(fv);
       
       float minE1, maxE1, minE2, maxE2;
       computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
       
       cv::Mat clean_frame;
       createBackgroundRemovedImage(frame, labels, rs.label, clean_frame);
       background_removed_frames.push_back(clean_frame);
       
       cv::Mat embimage;
       prepEmbeddingImage(clean_frame, embimage, rs.centroid.x, rs.centroid.y, angle,
                         minE1, maxE1, minE2, maxE2, 0);
       
       cv::Mat image_vector;
       prepareForEigenspace(embimage, image_vector);
       
       cv::Mat final_64x64 = image_vector.reshape(1, 64);
       final_64x64.convertTo(final_64x64, CV_8U);
       
       prepared_embeddings.push_back(final_64x64);
       
       cv::Point text_pos(rs.bbox.x, rs.bbox.y + rs.bbox.height + 15);
       drawFeatureText(features_frame, fv, text_pos);
     }
     
     if (show_embedding_debug && !prepared_embeddings.empty()) {
       int scale = 4;
       cv::Mat debug_display;
       
       if (prepared_embeddings.size() == 1) {
         cv::Mat scaled;
         cv::resize(prepared_embeddings[0], scaled, 
                   cv::Size(64 * scale, 64 * scale), 0, 0, cv::INTER_NEAREST);
         
         int display_width = 64 * scale + 40;
         int display_height = 64 * scale + 80;
         debug_display = cv::Mat(display_height, display_width, CV_8UC3, cv::Scalar(30, 30, 30));
         
         cv::putText(debug_display, "Prepared Embedding (64x64)", 
                    cv::Point(20, 25),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(100, 200, 255), 2);
         
         cv::Mat colored;
         cv::cvtColor(scaled, colored, cv::COLOR_GRAY2BGR);
         colored.copyTo(debug_display(cv::Rect(20, 40, 64 * scale, 64 * scale)));
         
         cv::rectangle(debug_display, cv::Point(20, 40), 
                      cv::Point(20 + 64 * scale, 40 + 64 * scale),
                      cv::Scalar(100, 200, 255), 2);
         
       } else {
         int imgs_per_row = 3;
         int num_rows = (prepared_embeddings.size() + imgs_per_row - 1) / imgs_per_row;
         int cell_size = 64 * scale;
         int spacing = 10;
         
         int display_width = imgs_per_row * (cell_size + spacing) + spacing;
         int display_height = num_rows * (cell_size + spacing) + spacing + 40;
         
         debug_display = cv::Mat(display_height, display_width, CV_8UC3, cv::Scalar(30, 30, 30));
         
         cv::putText(debug_display, "Prepared Embeddings (64x64 each)", 
                    cv::Point(20, 25),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(100, 200, 255), 2);
         
         for (size_t i = 0; i < prepared_embeddings.size(); i++) {
           int row = i / imgs_per_row;
           int col = i % imgs_per_row;
           int x = spacing + col * (cell_size + spacing);
           int y = spacing + 40 + row * (cell_size + spacing);
           
           cv::Mat scaled;
           cv::resize(prepared_embeddings[i], scaled, 
                     cv::Size(cell_size, cell_size), 0, 0, cv::INTER_NEAREST);
           
           cv::Mat colored;
           cv::cvtColor(scaled, colored, cv::COLOR_GRAY2BGR);
           colored.copyTo(debug_display(cv::Rect(x, y, cell_size, cell_size)));
           
           cv::rectangle(debug_display, cv::Point(x, y), 
                        cv::Point(x + cell_size, y + cell_size),
                        cv::Scalar(100, 200, 255), 2);
         }
       }
       
       cv::imshow("Prepared Embeddings (Debug)", debug_display);
     }
 
     cv::Mat annotated_frame = frame.clone();
     if (!region_stats.empty()) {
       drawRegionInfo(annotated_frame, region_stats, true, true, true);
     }
     
     cv::Mat baseline_frame = frame.clone();
     if (classification_mode && !region_stats.empty() && !database.empty()) {
       for (size_t i = 0; i < region_stats.size() && i < feature_vectors.size(); i++) {
         ClassificationResult result;
         int status = classifyNearestNeighbor(feature_vectors[i], database, std_devs, result);
         
         if (status == 0) {
           if (i == 0) {
             last_result = result;
             has_last_result = true;
           }
           
           std::string label_text;
           cv::Scalar color;
           
           if (isUnknownObject(result.distance, unknown_threshold)) {
             label_text = "UNKNOWN";
             color = cv::Scalar(0, 0, 255);
           } else {
             label_text = result.label;
             color = cv::Scalar(0, 255, 0);
           }
           
           cv::rectangle(baseline_frame, region_stats[i].bbox, color, 2);
           
           std::ostringstream oss;
           oss << label_text << " (" << static_cast<int>(result.confidence * 100) 
               << "%, d=" << std::fixed << std::setprecision(2) 
               << result.distance << ")";
           label_text = oss.str();
           
           cv::Point text_pos(region_stats[i].bbox.x, region_stats[i].bbox.y - 10);
           
           cv::putText(baseline_frame, label_text, text_pos, 
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                       cv::Scalar(0, 0, 0), 3);
           cv::putText(baseline_frame, label_text, text_pos, 
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                       color, 2);
         }
       }
     }
     
     cv::Mat eigenspace_frame = frame.clone();
     if (eigenspace_classification_mode && eigenspace_built && !region_stats.empty() && 
         !embedding_database.empty()) {
       for (size_t i = 0; i < region_stats.size(); i++) {
         cv::Moments moments = computeCentralMoments(labels, region_stats[i].label);
         double angle = computeOrientationAngle(moments);
         cv::RotatedRect obb = computeOrientedBoundingBox(labels, region_stats[i].label,
                                                           region_stats[i].centroid, angle);
         
         float minE1, maxE1, minE2, maxE2;
         computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
         
         cv::Mat clean_frame;
         createBackgroundRemovedImage(frame, labels, region_stats[i].label, clean_frame);
         
         cv::Mat embimage;
         prepEmbeddingImage(clean_frame, embimage, region_stats[i].centroid.x, 
                           region_stats[i].centroid.y, angle,
                           minE1, maxE1, minE2, maxE2, 0);
         
         cv::Mat image_vector;
         prepareForEigenspace(embimage, image_vector);
         
         cv::Mat projection;
         projectIntoEigenspace(image_vector, eigenspace, projection);
         
         std::string predicted_label;
         double distance;
         classifyEigenspace(projection, embedding_database, predicted_label, distance);
         
         if (i == 0) {
           last_result.label = predicted_label;
           last_result.distance = distance;
           last_result.confidence = computeConfidence(distance / 100.0);
           has_last_result = true;
         }
         
         cv::Scalar color(0, 165, 255);
         cv::rectangle(eigenspace_frame, region_stats[i].bbox, color, 2);
         
         double confidence = computeConfidence(distance / 100.0);
         
         std::ostringstream oss;
         oss << predicted_label << " (" << static_cast<int>(confidence * 100)
             << "%, d=" << std::fixed << std::setprecision(0) 
             << distance << ")";
         std::string label_text = oss.str();
         
         cv::Point text_pos(region_stats[i].bbox.x, region_stats[i].bbox.y - 10);
         
         cv::putText(eigenspace_frame, label_text, text_pos, 
                     cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                     cv::Scalar(0, 0, 0), 3);
         cv::putText(eigenspace_frame, label_text, text_pos, 
                     cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                     color, 2);
       }
     }
 
     static int frame_count = 0;
     if (frame_count++ % 30 == 0 && !valid_labels.empty()) {
       std::cout << "Frame info: " << valid_labels.size() << " regions, "
                 << "min area: " << min_region_area << " px (" 
                 << min_area_percent << "%)" << std::endl;
     }
 
     gui.setFeed("Original", frame, true);
     gui.setFeed("Thresholded", thresholded, show_threshold);
     gui.setFeed("Cleaned", cleaned, show_cleaned);
     gui.setFeed("Regions", region_map, show_regions);
     gui.setFeed("Annotated", annotated_frame, show_annotated);
     gui.setFeed("Features", features_frame, show_features);
     gui.setFeed("Baseline", baseline_frame, classification_mode);
     gui.setFeed("Eigenspace", eigenspace_frame, eigenspace_classification_mode);
     
     GUIState gui_state;
     gui_state.show_threshold = show_threshold;
     gui_state.show_cleaned = show_cleaned;
     gui_state.show_regions = show_regions;
     gui_state.show_annotated = show_annotated;
     gui_state.show_features = show_features;
     gui_state.show_baseline = classification_mode;
     gui_state.show_eigenspace = eigenspace_classification_mode;
     gui_state.classification_mode = classification_mode;
     gui_state.eigenspace_classification_mode = eigenspace_classification_mode;
     gui_state.use_saturation = use_saturation;
     gui_state.use_dynamic_threshold = use_dynamic;
     gui_state.manual_threshold = manual_threshold;
     gui_state.morph_close_size = morph_close_size;
     gui_state.morph_open_size = morph_open_size;
     gui_state.min_area_percent = min_area_percent;
     gui_state.unknown_threshold = unknown_threshold;
     gui_state.num_training_samples = database.size();
     gui_state.num_embeddings = embedding_database.size();
     gui_state.eigenspace_built = eigenspace_built;
     gui_state.num_regions_detected = region_stats.size();
     gui_state.last_classified_label = has_last_result ? last_result.label : "";
     gui_state.last_distance = has_last_result ? last_result.distance : 0.0;
     
     gui.updateState(gui_state);
     
     cv::Mat unified_display;
     gui.render(unified_display);
     cv::imshow("Object Recognition System", unified_display);
 
     char key = cv::waitKey(10);
     if (key == 'q') {
       break;
     } else if (key == 't') {
       show_threshold = !show_threshold;
       std::cout << "Threshold view: " << (show_threshold ? "ON" : "OFF") << std::endl;
     } else if (key == 'm') {
       show_cleaned = !show_cleaned;
       std::cout << "Cleaned view: " << (show_cleaned ? "ON" : "OFF") << std::endl;
     } else if (key == 'r') {
       show_regions = !show_regions;
       std::cout << "Regions view: " << (show_regions ? "ON" : "OFF") << std::endl;
     } else if (key == 'o') {
       show_annotated = !show_annotated;
       std::cout << "Annotated view: " << (show_annotated ? "ON" : "OFF") << std::endl;
     } else if (key == 'f') {
       show_features = !show_features;
       std::cout << "Features view: " << (show_features ? "ON" : "OFF") << std::endl;
     } else if (key == 'p') {
       std::cout << "\n========== FEATURE VECTORS ==========" << std::endl;
       for (size_t i = 0; i < feature_vectors.size(); i++) {
         std::string label = "Region " + std::to_string(i + 1);
         printFeatureVector(feature_vectors[i], label);
       }
       std::cout << "====================================\n" << std::endl;
     } else if (key == 'n') {
       if (feature_vectors.empty()) {
         showErrorDialog("Training Error", 
                        "No regions detected!",
                        "Place an object in view and try again.");
       } else if (feature_vectors.size() > 1) {
         showInfoDialog("Multiple Regions", 
                       "Multiple regions detected. Using largest region.");
         
         std::string label = promptForLabelGUI();
         if (!label.empty()) {
           writeFeatureToDatabase(DATABASE_FILE, label, feature_vectors[0]);
           std::cout << "Saved '" << label << "' to database." << std::endl;
           printFeatureVector(feature_vectors[0], label);
           
           cv::Moments moments = computeCentralMoments(labels, region_stats[0].label);
           double angle = computeOrientationAngle(moments);
           
           float minE1, maxE1, minE2, maxE2;
           computeProjectionExtents(labels, region_stats[0].label, region_stats[0].centroid,
                                   angle, minE1, maxE1, minE2, maxE2);
           
           cv::Mat embimage;
           prepEmbeddingImage(frame, embimage, region_stats[0].centroid.x,
                             region_stats[0].centroid.y, angle,
                             minE1, maxE1, minE2, maxE2, show_embedding_debug ? 1 : 0);
           
           std::string train_image_file = "../data/train_" + label + "_" + getTimestamp() + ".jpg";
           cv::imwrite(train_image_file, embimage);
           std::cout << "Saved training image: " << train_image_file << std::endl;
           
           if (show_embedding_debug) {
             cv::Mat image_vector;
             prepareForEigenspace(embimage, image_vector);
             cv::Mat final_64x64 = image_vector.reshape(1, 64);
             final_64x64.convertTo(final_64x64, CV_8U);
             
             std::string debug_file = "../data/debug_64x64_" + label + "_" + getTimestamp() + ".jpg";
             cv::imwrite(debug_file, final_64x64);
             std::cout << "Saved 64x64 debug: " << debug_file << std::endl;
           }
           
           readDatabase(DATABASE_FILE, database);
           if (classification_mode && !database.empty()) {
             computeStandardDeviations(database, std_devs);
           }
         }
       } else {
         std::string label = promptForLabelGUI();
         if (!label.empty()) {
           writeFeatureToDatabase(DATABASE_FILE, label, feature_vectors[0]);
           std::cout << "Saved '" << label << "' to database." << std::endl;
           printFeatureVector(feature_vectors[0], label);
           
           cv::Moments moments = computeCentralMoments(labels, region_stats[0].label);
           double angle = computeOrientationAngle(moments);
           
           float minE1, maxE1, minE2, maxE2;
           computeProjectionExtents(labels, region_stats[0].label, region_stats[0].centroid,
                                   angle, minE1, maxE1, minE2, maxE2);
           
           cv::Mat embimage;
           prepEmbeddingImage(frame, embimage, region_stats[0].centroid.x,
                             region_stats[0].centroid.y, angle,
                             minE1, maxE1, minE2, maxE2, 0);
           
           std::string train_image_file = "../data/train_" + label + "_" + getTimestamp() + ".jpg";
           cv::imwrite(train_image_file, embimage);
           std::cout << "Saved training image: " << train_image_file << std::endl;
           
           readDatabase(DATABASE_FILE, database);
           if (classification_mode && !database.empty()) {
             computeStandardDeviations(database, std_devs);
           }
         }
       }
     } else if (key == 'v') {
       std::cout << "\nOpening database management GUI..." << std::endl;
       openDatabaseManagementGUI(DATABASE_FILE);
       
       readDatabase(DATABASE_FILE, database);
       if (classification_mode && !database.empty()) {
         computeStandardDeviations(database, std_devs);
       }
       std::cout << "Database management closed. Reloaded " << database.size() 
                 << " samples." << std::endl;
     } else if (key == 'c') {
       classification_mode = !classification_mode;
       if (classification_mode) {
         int count = readDatabase(DATABASE_FILE, database);
         if (count <= 0) {
           showErrorDialog("Classification Error",
                          "Database is empty!",
                          "Use 'n' key to train objects first.");
           classification_mode = false;
         } else {
           computeStandardDeviations(database, std_devs);
           show_baseline = true;
           std::cout << "Baseline classification mode: ON" << std::endl;
           std::cout << "Loaded " << count << " training samples from database" << std::endl;
           std::cout << "Unknown threshold: " << unknown_threshold << std::endl;
         }
       } else {
         show_baseline = false;
         std::cout << "Baseline classification mode: OFF" << std::endl;
       }
     } else if (key == 'e') {
       if (!has_last_result) {
         showErrorDialog("Evaluation Error",
                        "No classification result available!",
                        "Enable classification ('c' or 'E') and ensure object is visible.");
       } else {
         std::string true_label = promptForTrueLabelGUI();
         if (!true_label.empty()) {
           std::string predicted = isUnknownObject(last_result.distance, unknown_threshold) 
                                   ? "UNKNOWN" : last_result.label;
           
           ClassifierType classifier_type;
           if (eigenspace_classification_mode) {
             classifier_type = CLASSIFIER_EIGENSPACE;
           } else if (classification_mode) {
             classifier_type = CLASSIFIER_BASELINE;
           } else {
             classifier_type = CLASSIFIER_UNKNOWN;
           }
           
           recordEvaluation(evaluation_results, true_label, predicted,
                           last_result.distance, last_result.confidence, classifier_type);
           
           std::string classifier_name = classifierTypeToString(classifier_type);
           std::cout << "Recorded [" << classifier_name << "]: True='" << true_label 
                     << "', Predicted='" << predicted 
                     << "', Distance=" << last_result.distance << std::endl;
           std::cout << "Total evaluations: " << evaluation_results.size() << std::endl;
           saveEvaluationResults(evaluation_results, EVALUATION_FILE);
         }
       }
     } else if (key == 'x') {
       if (evaluation_results.empty()) {
         int count = loadEvaluationResults(EVALUATION_FILE, evaluation_results);
         if (count <= 0) {
           showErrorDialog("Evaluation Results Not Found",
                          "No evaluation results available!",
                          "Use 'e' key to record classification results first.");
         }
       }
       
       if (!evaluation_results.empty()) {
         std::vector<std::string> labels = {"pen", "knife", "comb", "notebook", "keys"};
         
         std::map<ClassifierType, int> classifier_counts;
         for (const auto &result : evaluation_results) {
           classifier_counts[result.classifier]++;
         }
         
         if (classifier_counts[CLASSIFIER_BASELINE] > 0) {
           std::vector<std::vector<int>> baseline_matrix;
           buildConfusionMatrix(evaluation_results, labels, baseline_matrix, CLASSIFIER_BASELINE);
           printConfusionMatrix(baseline_matrix, labels, "BASELINE");
         }
         
         if (classifier_counts[CLASSIFIER_EIGENSPACE] > 0) {
           std::vector<std::vector<int>> eigenspace_matrix;
           buildConfusionMatrix(evaluation_results, labels, eigenspace_matrix, CLASSIFIER_EIGENSPACE);
           printConfusionMatrix(eigenspace_matrix, labels, "EIGENSPACE");
         }
         
         std::cout << "\nOpening confusion matrix comparison GUI..." << std::endl;
         displayConfusionMatrixComparison(evaluation_results, labels, "Confusion Matrix Comparison");
         std::cout << "Confusion matrix GUI closed." << std::endl;
       }
     } else if (key == 'b') {
       int count = readDatabase(DATABASE_FILE, database);
       if (count <= 0) {
         showErrorDialog("Eigenspace Build Error",
                        "No training data available!",
                        "Use 'n' key to train objects first.");
       } else {
         std::cout << "\nBuilding eigenspace from " << count << " training samples..." << std::endl;
         
         std::vector<cv::Mat> training_images;
         
         for (const auto &lf : database) {
           std::string image_file = "../data/train_" + lf.label + ".jpg";
           cv::Mat img = cv::imread(image_file);
           if (!img.empty()) {
             cv::Mat img_vector;
             prepareForEigenspace(img, img_vector);
             training_images.push_back(img_vector);
           }
         }
         
         if (training_images.size() < 2) {
           showErrorDialog("Eigenspace Build Error",
                          "Need at least 2 training images!",
                          "Train more objects with 'n' key.");
         } else {
           buildEigenspace(training_images, eigenspace, NUM_EIGENVALUES);
           saveEigenspace(eigenspace, EIGENSPACE_PREFIX);
           eigenspace_built = true;
           showInfoDialog("Eigenspace Built",
                         "Eigenspace created successfully!");
           std::cout << "Eigenspace built successfully!" << std::endl;
         }
       }
     } else if (key == 'T') {
       if (!eigenspace_built) {
         showErrorDialog("Eigenspace Training Error",
                        "Eigenspace not built yet!",
                        "Press 'b' to build eigenspace first.");
       } else if (feature_vectors.empty()) {
         showErrorDialog("Eigenspace Training Error",
                        "No regions detected!",
                        "Place an object in view and try again.");
       } else {
         std::string label = promptForLabelGUI();
         if (!label.empty() && !region_stats.empty()) {
           cv::Moments moments = computeCentralMoments(labels, region_stats[0].label);
           double angle = computeOrientationAngle(moments);
           cv::RotatedRect obb = computeOrientedBoundingBox(labels, region_stats[0].label,
                                                             region_stats[0].centroid, angle);
           
           float minE1, maxE1, minE2, maxE2;
           computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
           
           cv::Mat clean_frame;
           createBackgroundRemovedImage(frame, labels, region_stats[0].label, clean_frame);
           
           cv::Mat embimage;
           prepEmbeddingImage(clean_frame, embimage, region_stats[0].centroid.x,
                             region_stats[0].centroid.y, angle,
                             minE1, maxE1, minE2, maxE2, 0);
           
           cv::Mat image_vector;
           prepareForEigenspace(embimage, image_vector);
           
           cv::Mat projection;
           projectIntoEigenspace(image_vector, eigenspace, projection);
           
           EmbeddingFeature ef;
           ef.label = label;
           ef.embedding = projection.clone();
           embedding_database.push_back(ef);
           
           saveEmbeddingDatabase(embedding_database, EMBEDDING_DB_FILE);
           
           std::cout << "Saved eigenspace embedding for '" << label << "'" << std::endl;
           std::cout << "Total embeddings in database: " << embedding_database.size() << std::endl;
         }
       }
     } else if (key == 'E') {
       if (!eigenspace_built) {
         showErrorDialog("Eigenspace Classification Error",
                        "Eigenspace not built yet!",
                        "Press 'b' to build eigenspace first.");
       } else {
         eigenspace_classification_mode = !eigenspace_classification_mode;
         
         if (eigenspace_classification_mode) {
           if (embedding_database.empty()) {
             loadEmbeddingDatabase(embedding_database, EMBEDDING_DB_FILE);
             if (embedding_database.empty()) {
               showErrorDialog("Eigenspace Classification Error",
                              "No embeddings in database!",
                              "Use 'T' key to train eigenspace embeddings first.");
               eigenspace_classification_mode = false;
             } else {
               show_eigenspace = true;
               std::cout << "Eigenspace classification: ON" << std::endl;
               std::cout << "Using " << embedding_database.size() << " eigenspace embeddings" << std::endl;
             }
           } else {
             show_eigenspace = true;
             std::cout << "Eigenspace classification: ON" << std::endl;
             std::cout << "Using " << embedding_database.size() << " eigenspace embeddings" << std::endl;
           }
         } else {
           show_eigenspace = false;
           std::cout << "Eigenspace classification: OFF" << std::endl;
         }
       }
     } else if (key == 's') {
       std::string timestamp = getTimestamp();
       
       std::string unified_filename = "unified_gui_" + timestamp + ".jpg";
       cv::Mat unified_display;
       gui.render(unified_display);
       cv::imwrite(unified_filename, unified_display);
       std::cout << "Saved unified GUI: " << unified_filename << std::endl;
       
       std::string original_filename = "original_" + timestamp + ".jpg";
       std::string thresh_filename = "threshold_" + timestamp + ".jpg";
       std::string cleaned_filename = "cleaned_" + timestamp + ".jpg";
       std::string regions_filename = "regions_" + timestamp + ".jpg";
       std::string annotated_filename = "annotated_" + timestamp + ".jpg";
       std::string features_filename = "features_" + timestamp + ".jpg";
       
       cv::imwrite(original_filename, frame);
       cv::imwrite(thresh_filename, thresholded);
       cv::imwrite(cleaned_filename, cleaned);
       cv::imwrite(regions_filename, region_map);
       cv::imwrite(annotated_filename, annotated_frame);
       cv::imwrite(features_filename, features_frame);
       
       std::cout << "Saved individual frames:" << std::endl;
       std::cout << "  - " << original_filename << std::endl;
       std::cout << "  - " << thresh_filename << std::endl;
       std::cout << "  - " << cleaned_filename << std::endl;
       std::cout << "  - " << regions_filename << std::endl;
       std::cout << "  - " << annotated_filename << std::endl;
       std::cout << "  - " << features_filename << std::endl;
       
       if (classification_mode) {
         std::string baseline_filename = "baseline_" + timestamp + ".jpg";
         cv::imwrite(baseline_filename, baseline_frame);
         std::cout << "  - " << baseline_filename << " (baseline classification)" << std::endl;
       }
       
       if (eigenspace_classification_mode) {
         std::string eigenspace_filename = "eigenspace_" + timestamp + ".jpg";
         cv::imwrite(eigenspace_filename, eigenspace_frame);
         std::cout << "  - " << eigenspace_filename << " (eigenspace classification)" << std::endl;
       }
       
       std::cout << "  Found " << valid_labels.size() << " regions (min area: " 
                 << min_region_area << " pixels = " << min_area_percent << "%)" << std::endl;
       
       if (!feature_vectors.empty()) {
         std::cout << "\nFeature vectors saved:" << std::endl;
         for (size_t i = 0; i < feature_vectors.size(); i++) {
           std::string label = "Region " + std::to_string(i + 1);
           printFeatureVector(feature_vectors[i], label);
         }
       }
     } else if (key == 'a') {
       use_saturation = !use_saturation;
       std::cout << "Saturation enhancement: " << (use_saturation ? "ON" : "OFF") << std::endl;
     } else if (key == 'd') {
       use_dynamic = !use_dynamic;
       std::cout << "Dynamic threshold: " << (use_dynamic ? "ON" : "OFF") << std::endl;
       if (!use_dynamic) {
         std::cout << "Manual threshold: " << manual_threshold << std::endl;
       }
     } else if (key == '+' || key == '=') {
       manual_threshold = std::min(255, manual_threshold + 5);
       std::cout << "Manual threshold: " << manual_threshold << std::endl;
     } else if (key == '-' || key == '_') {
       manual_threshold = std::max(0, manual_threshold - 5);
       std::cout << "Manual threshold: " << manual_threshold << std::endl;
     } else if (key == '[') {
       morph_close_size = std::max(0, morph_close_size - 2);
       std::cout << "Closing size (fill holes): " << morph_close_size << std::endl;
     } else if (key == ']') {
       morph_close_size = std::min(21, morph_close_size + 2);
       std::cout << "Closing size (fill holes): " << morph_close_size << std::endl;
     } else if (key == '{') {
       morph_open_size = std::max(0, morph_open_size - 2);
       std::cout << "Opening size (remove noise): " << morph_open_size << std::endl;
     } else if (key == '}') {
       morph_open_size = std::min(21, morph_open_size + 2);
       std::cout << "Opening size (remove noise): " << morph_open_size << std::endl;
     } else if (key == '<' || key == ',') {
       min_area_percent = std::max(0.1f, min_area_percent - 0.1f);
       int area_pixels = static_cast<int>(total_pixels * min_area_percent / 100.0);
       std::cout << "Minimum region area: " << min_area_percent << "% (" 
                 << area_pixels << " pixels)" << std::endl;
     } else if (key == '>' || key == '.') {
       min_area_percent = std::min(10.0f, min_area_percent + 0.1f);
       int area_pixels = static_cast<int>(total_pixels * min_area_percent / 100.0);
       std::cout << "Minimum region area: " << min_area_percent << "% (" 
                 << area_pixels << " pixels)" << std::endl;
     } else if (key == 'u') {
       unknown_threshold = std::max(0.5f, unknown_threshold - 0.1f);
       std::cout << "Unknown object threshold: " << unknown_threshold << std::endl;
     } else if (key == 'U') {
       unknown_threshold = std::min(5.0f, unknown_threshold + 0.1f);
       std::cout << "Unknown object threshold: " << unknown_threshold << std::endl;
     } else if (key == 'l') {
       std::string image_path = "";
       cv::Mat input_dialog(150, 500, CV_8UC3, cv::Scalar(50, 50, 50));
       
       cv::namedWindow("Load Image", cv::WINDOW_AUTOSIZE);
       
       bool entering_path = true;
       while (entering_path) {
         input_dialog.setTo(cv::Scalar(50, 50, 50));
         
         cv::putText(input_dialog, "LOAD IMAGE", cv::Point(170, 35),
                     cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 200, 255), 2);
         
         cv::putText(input_dialog, "Enter image path:", cv::Point(20, 65),
                     cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
         
         cv::rectangle(input_dialog, cv::Point(20, 75), cv::Point(480, 105),
                       cv::Scalar(70, 70, 70), -1);
         cv::rectangle(input_dialog, cv::Point(20, 75), cv::Point(480, 105),
                       cv::Scalar(150, 150, 150), 2);
         
         cv::putText(input_dialog, image_path, cv::Point(25, 93),
                     cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
         
         cv::putText(input_dialog, "ENTER - Load    ESC - Cancel", cv::Point(120, 130),
                     cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
         
         cv::imshow("Load Image", input_dialog);
         
         int input_key = cv::waitKey(0);
         
         if (input_key == 27) {
           entering_path = false;
         } else if (input_key == 13 || input_key == 10) {
           if (!image_path.empty()) {
             cv::Mat loaded = cv::imread(image_path);
             if (!loaded.empty()) {
               static_frame = loaded;
               use_camera = false;
               std::cout << "Loaded image: " << image_path << std::endl;
               std::cout << "Image size: " << loaded.cols << "x" << loaded.rows << std::endl;
               std::cout << "Press 'l' again to return to camera mode" << std::endl;
             } else {
               showErrorDialog("Load Error", "Could not load image!", image_path);
             }
           } else {
             use_camera = true;
             std::cout << "Returning to camera mode" << std::endl;
           }
           entering_path = false;
         } else if (input_key == 8 || input_key == 127) {
           if (!image_path.empty()) {
             image_path.pop_back();
           }
         } else if (input_key >= 32 && input_key <= 126) {
           if (image_path.length() < 200) {
             image_path += (char)input_key;
           }
         }
       }
       
       cv::destroyWindow("Load Image");
     } else if (key == 'w') {
       show_embedding_debug = !show_embedding_debug;
       std::cout << "Embedding debug window: " << (show_embedding_debug ? "ON" : "OFF") << std::endl;
       if (!show_embedding_debug) {
         cv::destroyWindow("Prepared Embeddings (Debug)");
       }
      } else if (key == 'z') {
        // Visualize embeddings in 2D
        if (embedding_database.empty()) {
          int count = loadEmbeddingDatabase(embedding_database, EMBEDDING_DB_FILE);
          if (count <= 0) {
            showErrorDialog("Visualization Error",
                           "No embeddings found!",
                           "Train eigenspace embeddings with 'T' key first.");
          }
        }
        
        if (!embedding_database.empty()) {
          std::cout << "\n========== 2D EMBEDDING VISUALIZATION ==========" << std::endl;
          std::cout << "Projecting " << embedding_database.size() 
                    << " embeddings to 2D space..." << std::endl;
          
          visualizeEmbeddings2D(embedding_database, "Embedding Space - 2D Projection");
          
          std::cout << "Visualization closed." << std::endl;
          std::cout << "================================================\n" << std::endl;
        }
      }      
   }
 
   delete capdev;
   cv::destroyAllWindows();
   std::cout << "Terminating" << std::endl;
 
   return 0;
 }