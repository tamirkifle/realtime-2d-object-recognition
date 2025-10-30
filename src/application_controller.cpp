/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of application controller coordinating workflows.
 * Manages interaction between GUI, database, classifiers, and eigenspace
 * for seamless training, classification, and evaluation operations.
 * Handles automatic directory creation for organized file storage.
 */

 #include "application_controller.h"
 #include "database_gui.h"
 #include "confusion_matrix_gui.h"
 #include "gui.h"
 #include "embedding_viz.h"
 #include "batch_utils.h"
 #include <iostream>
 #include <sstream>
 #include <iomanip>
 #include <ctime>
 #include <dirent.h>
 #include <algorithm>
 #include <eigenspace.h>
 #include <set>

 
 std::string getTimestamp() {
   auto now = std::time(nullptr);
   auto tm = *std::localtime(&now);
   std::ostringstream oss;
   oss << std::put_time(&tm, "%Y%m%d_%H%M%S");
   return oss.str();
 }
 
 ApplicationController::ApplicationController(const std::string &database_path,
                                              const std::string &evaluation_path,
                                              const std::string &eigenspace_prefix,
                                              const std::string &embedding_db_path)
   : database_path_(database_path),
     evaluation_path_(evaluation_path),
     eigenspace_prefix_(eigenspace_prefix),
     embedding_db_path_(embedding_db_path),
     classification_mode_(false),
     eigenspace_classification_mode_(false),
     eigenspace_built_(false),
     has_last_result_(false) {
   
   // Ensure train_images subdirectory exists for real-time training
   createDirectoryIfNotExists("../data/train_images");
   
   // Load database if it exists, otherwise create new one
   if (databaseExists(database_path_)) {
     reloadDatabase();
   } else {
     createDatabase(database_path_);
   }
 }
 
 void ApplicationController::reloadDatabase() {
   readDatabase(database_path_, database_);
   
   // Compute standard deviations if database is non-empty
   if (!database_.empty()) {
     computeStandardDeviations(database_, std_devs_);
   }
 }
 
 void ApplicationController::handleBaselineTraining(
     cv::Mat &frame, cv::Mat &labels,
     const std::vector<RegionStats> &region_stats,
     const std::vector<FeatureVector> &feature_vectors) {
   
   // Validate that regions were detected
   if (feature_vectors.empty()) {
     showErrorDialog("Training Error", 
                    "No regions detected!",
                    "Place an object in view and try again.");
     return;
   }
   
   // Inform user if multiple regions detected
   if (feature_vectors.size() > 1) {
     showInfoDialog("Multiple Regions", 
                   "Multiple regions detected. Using largest region.");
   }
   
   // Prompt for object label via GUI
   std::string label = promptForLabelGUI();
   if (label.empty()) return;
   
   // Save feature vector to database
   writeFeatureToDatabase(database_path_, label, feature_vectors[0]);
   
   // Generate timestamp for unique filenames
   std::string timestamp = getTimestamp();
   std::string filename_prefix = "train_" + label + "_" + timestamp;
   
   // Use shared training image preparation logic
   int status = prepareTrainingImages(frame, label, "../data/train_images", 
                                      filename_prefix, false, 5, 3, 0.5);
   
   if (status == 0) {
     std::cout << "Saved 4 rotated 64x64 training images for: " << label << std::endl;
   } else {
     showErrorDialog("Training Error",
                    "Could not prepare training images!",
                    "Make sure object is clearly visible.");
   }
   
   // Reload database to update in-memory structures
   reloadDatabase();
 }
 
 void ApplicationController::handleEigenspaceTraining(
     cv::Mat &frame, cv::Mat &labels,
     const std::vector<RegionStats> &region_stats) {
   
   // Verify eigenspace exists
   if (!eigenspace_built_) {
     showErrorDialog("Eigenspace Training Error",
                    "Eigenspace not built yet!",
                    "Press 'b' to build eigenspace first.");
     return;
   }
   
   // Validate regions detected
   if (region_stats.empty()) {
     showErrorDialog("Eigenspace Training Error",
                    "No regions detected!",
                    "Place an object in view and try again.");
     return;
   }
   
   // Prompt for object label via GUI
   std::string label = promptForLabelGUI();
   if (label.empty()) return;
   
   // Compute orientation and oriented bounding box
   cv::Moments moments = computeCentralMoments(labels, region_stats[0].label);
   double angle = computeOrientationAngle(moments);
   cv::RotatedRect obb = computeOrientedBoundingBox(labels, region_stats[0].label,
                                                     region_stats[0].centroid, angle);
   
   // Compute extents from OBB for consistent cropping
   float minE1, maxE1, minE2, maxE2;
   computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
   
   // Create clean image with background removed
   cv::Mat clean_frame;
   createBackgroundRemovedImage(frame, labels, region_stats[0].label, clean_frame);
   
   // Prepare embedding image
   cv::Mat embimage;
   prepEmbeddingImage(clean_frame, embimage, region_stats[0].centroid.x,
                     region_stats[0].centroid.y, angle,
                     minE1, maxE1, minE2, maxE2, 0);
   
   // Project into eigenspace
   cv::Mat image_vector;
   prepareForEigenspace(embimage, image_vector);
   
   cv::Mat projection;
   projectIntoEigenspace(image_vector, eigenspace_, projection);
   
   // Save embedding to database
   EmbeddingFeature ef;
   ef.label = label;
   ef.embedding = projection.clone();
   embedding_database_.push_back(ef);
   
   saveEmbeddingDatabase(embedding_database_, embedding_db_path_);
 }
 
 void ApplicationController::toggleBaselineClassification() {
   classification_mode_ = !classification_mode_;
   
   // Load and prepare database when enabling classification
   if (classification_mode_) {
     int count = readDatabase(database_path_, database_);
     if (count <= 0) {
       showErrorDialog("Classification Error",
                      "Database is empty!",
                      "Use 'n' key to train objects first.");
       classification_mode_ = false;
     } else {
       computeStandardDeviations(database_, std_devs_);
     }
   }
 }
 
 void ApplicationController::toggleEigenspaceClassification() {
   // Verify eigenspace is built
   if (!eigenspace_built_) {
     showErrorDialog("Eigenspace Classification Error",
                    "Eigenspace not built yet!",
                    "Press 'b' to build eigenspace first.");
     return;
   }
   
   eigenspace_classification_mode_ = !eigenspace_classification_mode_;
   
   // Load embedding database when enabling classification
   if (eigenspace_classification_mode_) {
     if (embedding_database_.empty()) {
       loadEmbeddingDatabase(embedding_database_, embedding_db_path_);
       if (embedding_database_.empty()) {
         showErrorDialog("Eigenspace Classification Error",
                        "No embeddings in database!",
                        "Use 'T' key to train eigenspace embeddings first.");
         eigenspace_classification_mode_ = false;
       }
     }
   }
 }
 
 cv::Mat ApplicationController::createBaselineView(
     cv::Mat &frame,
     const std::vector<RegionStats> &region_stats,
     const std::vector<FeatureVector> &feature_vectors,
     float unknown_threshold) {
   
   cv::Mat baseline_frame = frame.clone();
   
   // Skip if classification not active or no data
   if (!classification_mode_ || region_stats.empty() || database_.empty()) {
     return baseline_frame;
   }
   
   // Classify each detected region
   for (size_t i = 0; i < region_stats.size() && i < feature_vectors.size(); i++) {
     ClassificationResult result;
     int status = classifyNearestNeighbor(feature_vectors[i], database_, 
                                         std_devs_, result);
     
     if (status == 0) {
       // Save result for first region (used in evaluation)
       if (i == 0) {
         last_result_ = result;
         has_last_result_ = true;
       }
       
       // Determine if object is unknown
       std::string label_text;
       cv::Scalar color;
       
       if (isUnknownObject(result.distance, unknown_threshold)) {
         label_text = "UNKNOWN";
         color = cv::Scalar(0, 0, 255);  // Red for unknown
       } else {
         label_text = result.label;
         color = cv::Scalar(0, 255, 0);  // Green for known
       }
       
       // Draw bounding box
       cv::rectangle(baseline_frame, region_stats[i].bbox, color, 2);
       
       // Format label with confidence and distance
       std::ostringstream oss;
       oss << label_text << " (" << static_cast<int>(result.confidence * 100) 
           << "%, d=" << std::fixed << std::setprecision(2) 
           << result.distance << ")";
       label_text = oss.str();
       
       // Draw label with shadow for readability
       cv::Point text_pos(region_stats[i].bbox.x, region_stats[i].bbox.y - 10);
       
       cv::putText(baseline_frame, label_text, text_pos, 
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                   cv::Scalar(0, 0, 0), 3);
       cv::putText(baseline_frame, label_text, text_pos, 
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                   color, 2);
     }
   }
   
   return baseline_frame;
 }

 cv::Mat ApplicationController::createEigenspaceView(
     cv::Mat &frame, cv::Mat &labels,
     const std::vector<RegionStats> &region_stats, float unknown_threshold) {

   cv::Mat eigenspace_frame = frame.clone();
   
   // Skip if classification not active or no data
   if (!eigenspace_classification_mode_ || !eigenspace_built_ || 
       region_stats.empty() || embedding_database_.empty()) {
     return eigenspace_frame;
   }
   
   // Process each detected region through eigenspace
   for (size_t i = 0; i < region_stats.size(); i++) {
     // Compute orientation and OBB
     cv::Moments moments = computeCentralMoments(labels, region_stats[i].label);
     double angle = computeOrientationAngle(moments);
     cv::RotatedRect obb = computeOrientedBoundingBox(labels, region_stats[i].label,
                                                       region_stats[i].centroid, angle);
     
     // Get extents from OBB
     float minE1, maxE1, minE2, maxE2;
     computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
     
     // Create clean image with background removed
     cv::Mat clean_frame;
     createBackgroundRemovedImage(frame, labels, region_stats[i].label, clean_frame);
     
     // Prepare embedding image
     cv::Mat embimage;
     prepEmbeddingImage(clean_frame, embimage, region_stats[i].centroid.x, 
                       region_stats[i].centroid.y, angle,
                       minE1, maxE1, minE2, maxE2, 0);
     
     // Project into eigenspace
     cv::Mat image_vector;
     prepareForEigenspace(embimage, image_vector);
     
     cv::Mat projection;
     projectIntoEigenspace(image_vector, eigenspace_, projection);

     // Classify using eigenspace embedding
     std::string predicted_label;
     double distance;
     double confidence;
     classifyEigenspace(projection, embedding_database_, predicted_label,
                        distance, confidence);

     // Save result for first region
     if (i == 0) {
       last_result_.label = predicted_label;
       last_result_.distance = distance;
       last_result_.confidence = confidence;
       has_last_result_ = true;
     }

     // Determine if object is unknown based on confidence threshold
     std::string label_text;
     cv::Scalar color;

     if (confidence < unknown_threshold) {
       label_text = "UNKNOWN";
       color = cv::Scalar(0, 0, 255); // Red for unknown
     } else {
       label_text = predicted_label;
       color = cv::Scalar(0, 165, 255); // Orange for known
     }

     // Draw bounding box
     cv::rectangle(eigenspace_frame, region_stats[i].bbox, color, 2);

     // Format label with softmax confidence
     std::ostringstream oss;
     oss << label_text << " (" << static_cast<int>(confidence * 100)
         << "%, d=" << std::fixed << std::setprecision(0) << distance << ")";
     label_text = oss.str();

     // Draw label with shadow
     cv::Point text_pos(region_stats[i].bbox.x, region_stats[i].bbox.y - 10);
     
     cv::putText(eigenspace_frame, label_text, text_pos, 
                 cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                 cv::Scalar(0, 0, 0), 3);
     cv::putText(eigenspace_frame, label_text, text_pos, 
                 cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                 color, 2);
   }
   
   return eigenspace_frame;
 }

 void ApplicationController::handleEvaluation() {
   // Verify classification result is available
   if (!has_last_result_) {
     showErrorDialog("Evaluation Error",
                    "No classification result available!",
                    "Enable classification ('c' or 'E') and ensure object is visible.");
     return;
   }
   
   // Prompt for ground truth label
   std::string true_label = promptForTrueLabelGUI();
   if (true_label.empty()) return;
   
   std::string predicted = last_result_.label;
   
   // Determine which classifier was active
   ClassifierType classifier_type;
   if (eigenspace_classification_mode_) {
     classifier_type = CLASSIFIER_EIGENSPACE;
   } else if (classification_mode_) {
     classifier_type = CLASSIFIER_BASELINE;
   } else {
     classifier_type = CLASSIFIER_UNKNOWN;
   }
   
   // Record evaluation result
   recordEvaluation(evaluation_results_, true_label, predicted,
                   last_result_.distance, last_result_.confidence, classifier_type);
   
   // Save to CSV file
   saveEvaluationResults(evaluation_results_, evaluation_path_);
 }
 
 void ApplicationController::handleDatabaseManagement() {
   openDatabaseManagementGUI(database_path_);
   
   // Reload database after potential modifications
   reloadDatabase();
 }
 
 void ApplicationController::handleConfusionMatrixComparison() {
   // Load evaluation results if not already in memory
   if (evaluation_results_.empty()) {
     int count = loadEvaluationResults(evaluation_path_, evaluation_results_);
     if (count <= 0) {
       showErrorDialog("Evaluation Results Not Found",
                      "No evaluation results available!",
                      "Use 'e' key to record classification results first.");
       return;
     }
   }

   // Extract unique labels from evaluation results
   std::set<std::string> unique_labels_set;
   for (const auto &result : evaluation_results_) {
     unique_labels_set.insert(result.true_label);
     unique_labels_set.insert(result.predicted_label);
   }

   // Convert to sorted vector for consistent matrix ordering
   std::vector<std::string> labels(unique_labels_set.begin(),
                                   unique_labels_set.end());
   std::sort(labels.begin(), labels.end());

   // Count which classifiers have results
   std::map<ClassifierType, int> classifier_counts;
   for (const auto &result : evaluation_results_) {
     classifier_counts[result.classifier]++;
   }
   // Print baseline confusion matrix to console
   if (classifier_counts[CLASSIFIER_BASELINE] > 0) {
     std::vector<std::vector<int>> baseline_matrix;
     buildConfusionMatrix(evaluation_results_, labels, baseline_matrix, CLASSIFIER_BASELINE);
     printConfusionMatrix(baseline_matrix, labels, "BASELINE");
   }
   
   // Print eigenspace confusion matrix to console
   if (classifier_counts[CLASSIFIER_EIGENSPACE] > 0) {
     std::vector<std::vector<int>> eigenspace_matrix;
     buildConfusionMatrix(evaluation_results_, labels, eigenspace_matrix, CLASSIFIER_EIGENSPACE);
     printConfusionMatrix(eigenspace_matrix, labels, "EIGENSPACE");
   }
   
   // Display GUI comparison window
   displayConfusionMatrixComparison(evaluation_results_, labels, 
                                   "Confusion Matrix Comparison");
 }
 
 void ApplicationController::buildEigenspaceFromDatabase() {
   // Load baseline database
   int count = readDatabase(database_path_, database_);
   if (count <= 0) {
     showErrorDialog("Eigenspace Build Error",
                    "No training data available!",
                    "Use 'n' key to train objects first.");
     return;
   }
   
   // Scan train_images subdirectory for all training images
   std::vector<cv::Mat> training_images;
   std::string train_images_dir = "../data/train_images";
   
   DIR *dir = opendir(train_images_dir.c_str());
   if (!dir) {
     showErrorDialog("Eigenspace Build Error",
                    "Cannot open train_images directory!",
                    "Make sure ../data/train_images/ exists.");
     return;
   }
   
   struct dirent *entry;
   std::vector<std::string> image_files;
   
   // Collect all training image files (excluding debug images)
   while ((entry = readdir(dir)) != nullptr) {
     std::string filename = entry->d_name;
     if (filename.find("train_") == 0 && 
         filename.find("debug") == std::string::npos &&
         filename.find(".jpg") != std::string::npos) {
       image_files.push_back(train_images_dir + "/" + filename);
     }
   }
   closedir(dir);
   
   // Sort for consistent ordering
   std::sort(image_files.begin(), image_files.end());
   
   // Load and prepare each image for eigenspace
   std::cout << "Loading " << image_files.size() << " training images from " 
             << train_images_dir << std::endl;
   
   for (const auto &filepath : image_files) {
     cv::Mat img = cv::imread(filepath, cv::IMREAD_GRAYSCALE);
     if (!img.empty()) {
       // Images are already 64x64 and prepared, just flatten to vector
       img.convertTo(img, CV_32F);
       cv::Mat img_vector = img.reshape(1, 1);
       training_images.push_back(img_vector);
       
       // Extract filename for logging
       std::string filename = filepath.substr(filepath.find_last_of('/') + 1);
       std::cout << "  Loaded: " << filename << " (" << img.cols << "x" << img.rows << ")" << std::endl;
     }
   }
   
   // Verify sufficient training images
   if (training_images.size() < 2) {
     showErrorDialog("Eigenspace Build Error",
                    "Need at least 2 training images!",
                    "Train more objects with 'n' key.");
     return;
   }
   
   // Build eigenspace using PCA
   std::cout << "Building eigenspace from " << training_images.size() 
             << " images..." << std::endl;
   ::buildEigenspace(training_images, eigenspace_, NUM_EIGENVALUES);
   saveEigenspace(eigenspace_, eigenspace_prefix_);
   eigenspace_built_ = true;
   
   showInfoDialog("Eigenspace Built", "Eigenspace created successfully!");
 }
 
 void ApplicationController::visualizeEmbeddings() {
   // Load embedding database if not in memory
   if (embedding_database_.empty()) {
     int count = loadEmbeddingDatabase(embedding_database_, embedding_db_path_);
     if (count <= 0) {
       showErrorDialog("Visualization Error",
                      "No embeddings found!",
                      "Train eigenspace embeddings with 'T' key first.");
       return;
     }
   }
   
   // Display 2D PCA projection of embeddings
   visualizeEmbeddings2D(embedding_database_, "Embedding Space - 2D Projection");
 }