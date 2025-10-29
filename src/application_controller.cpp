/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of application controller.
 */

 #include "application_controller.h"
 #include "gui.h"
 #include "embedding_viz.h"
 #include <iostream>
 #include <sstream>
 #include <iomanip>
 #include <ctime>
 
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
   
   if (databaseExists(database_path_)) {
     reloadDatabase();
   } else {
     createDatabase(database_path_);
   }
 }
 
 void ApplicationController::reloadDatabase() {
   int count = readDatabase(database_path_, database_);
   if (count > 0) {
     computeStandardDeviations(database_, std_devs_);
     std::cout << "Loaded " << count << " training samples" << std::endl;
   }
 }
 
 void ApplicationController::handleBaselineTraining(
     cv::Mat &frame, cv::Mat &labels,
     const std::vector<RegionStats> &region_stats,
     const std::vector<FeatureVector> &feature_vectors) {
   
   if (feature_vectors.empty()) {
     showErrorDialog("Training Error", 
                    "No regions detected!",
                    "Place an object in view and try again.");
     return;
   }
   
   if (feature_vectors.size() > 1) {
     showInfoDialog("Multiple Regions", 
                   "Multiple regions detected. Using largest region.");
   }
   
   std::string label = promptForLabelGUI();
   if (label.empty()) return;
   
   writeFeatureToDatabase(database_path_, label, feature_vectors[0]);
   std::cout << "Saved '" << label << "' to database." << std::endl;
   printFeatureVector(feature_vectors[0], label);
   
   cv::Moments moments = computeCentralMoments(labels, region_stats[0].label);
   double angle = computeOrientationAngle(moments);
   
   float minE1, maxE1, minE2, maxE2;
   computeProjectionExtents(labels, region_stats[0].label, 
                           region_stats[0].centroid, angle,
                           minE1, maxE1, minE2, maxE2);
   
   cv::Mat embimage;
   prepEmbeddingImage(frame, embimage, region_stats[0].centroid.x,
                     region_stats[0].centroid.y, angle,
                     minE1, maxE1, minE2, maxE2, 0);
   
   std::string train_image_file = "../data/train_" + label + "_" + 
                                  getTimestamp() + ".jpg";
   cv::imwrite(train_image_file, embimage);
   std::cout << "Saved training image: " << train_image_file << std::endl;
   
   reloadDatabase();
 }
 
 void ApplicationController::handleEigenspaceTraining(
     cv::Mat &frame, cv::Mat &labels,
     const std::vector<RegionStats> &region_stats) {
   
   if (!eigenspace_built_) {
     showErrorDialog("Eigenspace Training Error",
                    "Eigenspace not built yet!",
                    "Press 'b' to build eigenspace first.");
     return;
   }
   
   if (region_stats.empty()) {
     showErrorDialog("Eigenspace Training Error",
                    "No regions detected!",
                    "Place an object in view and try again.");
     return;
   }
   
   std::string label = promptForLabelGUI();
   if (label.empty()) return;
   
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
   projectIntoEigenspace(image_vector, eigenspace_, projection);
   
   EmbeddingFeature ef;
   ef.label = label;
   ef.embedding = projection.clone();
   embedding_database_.push_back(ef);
   
   saveEmbeddingDatabase(embedding_database_, embedding_db_path_);
   
   std::cout << "Saved eigenspace embedding for '" << label << "'" << std::endl;
   std::cout << "Total embeddings: " << embedding_database_.size() << std::endl;
 }
 
 void ApplicationController::toggleBaselineClassification() {
   classification_mode_ = !classification_mode_;
   
   if (classification_mode_) {
     int count = readDatabase(database_path_, database_);
     if (count <= 0) {
       showErrorDialog("Classification Error",
                      "Database is empty!",
                      "Use 'n' key to train objects first.");
       classification_mode_ = false;
     } else {
       computeStandardDeviations(database_, std_devs_);
       std::cout << "Baseline classification: ON (" << count << " samples)" << std::endl;
     }
   } else {
     std::cout << "Baseline classification: OFF" << std::endl;
   }
 }
 
 void ApplicationController::toggleEigenspaceClassification() {
   if (!eigenspace_built_) {
     showErrorDialog("Eigenspace Classification Error",
                    "Eigenspace not built yet!",
                    "Press 'b' to build eigenspace first.");
     return;
   }
   
   eigenspace_classification_mode_ = !eigenspace_classification_mode_;
   
   if (eigenspace_classification_mode_) {
     if (embedding_database_.empty()) {
       loadEmbeddingDatabase(embedding_database_, embedding_db_path_);
       if (embedding_database_.empty()) {
         showErrorDialog("Eigenspace Classification Error",
                        "No embeddings in database!",
                        "Use 'T' key to train eigenspace embeddings first.");
         eigenspace_classification_mode_ = false;
         return;
       }
     }
     std::cout << "Eigenspace classification: ON (" 
               << embedding_database_.size() << " embeddings)" << std::endl;
   } else {
     std::cout << "Eigenspace classification: OFF" << std::endl;
   }
 }
 
 cv::Mat ApplicationController::createBaselineView(
     cv::Mat &frame,
     const std::vector<RegionStats> &region_stats,
     const std::vector<FeatureVector> &feature_vectors,
     float unknown_threshold) {
   
   cv::Mat baseline_frame = frame.clone();
   
   if (!classification_mode_ || region_stats.empty() || database_.empty()) {
     return baseline_frame;
   }
   
   for (size_t i = 0; i < region_stats.size() && i < feature_vectors.size(); i++) {
     ClassificationResult result;
     int status = classifyNearestNeighbor(feature_vectors[i], database_, 
                                         std_devs_, result);
     
     if (status == 0) {
       if (i == 0) {
         last_result_ = result;
         has_last_result_ = true;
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
   
   return baseline_frame;
 }
 
 cv::Mat ApplicationController::createEigenspaceView(
     cv::Mat &frame, cv::Mat &labels,
     const std::vector<RegionStats> &region_stats) {
   
   cv::Mat eigenspace_frame = frame.clone();
   
   if (!eigenspace_classification_mode_ || !eigenspace_built_ || 
       region_stats.empty() || embedding_database_.empty()) {
     return eigenspace_frame;
   }
   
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
     projectIntoEigenspace(image_vector, eigenspace_, projection);
     
     std::string predicted_label;
     double distance;
     classifyEigenspace(projection, embedding_database_, predicted_label, distance);
     
     if (i == 0) {
       last_result_.label = predicted_label;
       last_result_.distance = distance;
       last_result_.confidence = computeConfidence(distance / 100.0);
       has_last_result_ = true;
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
   
   return eigenspace_frame;
 }
 
 void ApplicationController::handleEvaluation() {
   if (!has_last_result_) {
     showErrorDialog("Evaluation Error",
                    "No classification result available!",
                    "Enable classification ('c' or 'E') and ensure object is visible.");
     return;
   }
   
   std::string true_label = promptForTrueLabelGUI();
   if (true_label.empty()) return;
   
   std::string predicted = last_result_.label;
   
   ClassifierType classifier_type;
   if (eigenspace_classification_mode_) {
     classifier_type = CLASSIFIER_EIGENSPACE;
   } else if (classification_mode_) {
     classifier_type = CLASSIFIER_BASELINE;
   } else {
     classifier_type = CLASSIFIER_UNKNOWN;
   }
   
   recordEvaluation(evaluation_results_, true_label, predicted,
                   last_result_.distance, last_result_.confidence, classifier_type);
   
   std::string classifier_name = classifierTypeToString(classifier_type);
   std::cout << "Recorded [" << classifier_name << "]: True='" << true_label 
             << "', Predicted='" << predicted 
             << "', Distance=" << last_result_.distance << std::endl;
   
   saveEvaluationResults(evaluation_results_, evaluation_path_);
 }
 
 void ApplicationController::handleDatabaseManagement() {
   std::cout << "\nOpening database management GUI..." << std::endl;
   openDatabaseManagementGUI(database_path_);
   reloadDatabase();
   std::cout << "Database management closed. Reloaded " << database_.size() 
             << " samples." << std::endl;
 }
 
 void ApplicationController::handleConfusionMatrixComparison() {
   if (evaluation_results_.empty()) {
     int count = loadEvaluationResults(evaluation_path_, evaluation_results_);
     if (count <= 0) {
       showErrorDialog("Evaluation Results Not Found",
                      "No evaluation results available!",
                      "Use 'e' key to record classification results first.");
       return;
     }
   }
   
   std::vector<std::string> labels = {"pen", "knife", "comb", "notebook", "keys"};
   
   std::map<ClassifierType, int> classifier_counts;
   for (const auto &result : evaluation_results_) {
     classifier_counts[result.classifier]++;
   }
   
   if (classifier_counts[CLASSIFIER_BASELINE] > 0) {
     std::vector<std::vector<int>> baseline_matrix;
     buildConfusionMatrix(evaluation_results_, labels, baseline_matrix, CLASSIFIER_BASELINE);
     printConfusionMatrix(baseline_matrix, labels, "BASELINE");
   }
   
   if (classifier_counts[CLASSIFIER_EIGENSPACE] > 0) {
     std::vector<std::vector<int>> eigenspace_matrix;
     buildConfusionMatrix(evaluation_results_, labels, eigenspace_matrix, CLASSIFIER_EIGENSPACE);
     printConfusionMatrix(eigenspace_matrix, labels, "EIGENSPACE");
   }
   
   std::cout << "\nOpening confusion matrix comparison GUI..." << std::endl;
   displayConfusionMatrixComparison(evaluation_results_, labels, 
                                   "Confusion Matrix Comparison");
   std::cout << "Confusion matrix GUI closed." << std::endl;
 }
 
 void ApplicationController::buildEigenspaceFromDatabase() {
   int count = readDatabase(database_path_, database_);
   if (count <= 0) {
     showErrorDialog("Eigenspace Build Error",
                    "No training data available!",
                    "Use 'n' key to train objects first.");
     return;
   }
   
   std::cout << "\nBuilding eigenspace from " << count << " training samples..." << std::endl;
   
   std::vector<cv::Mat> training_images;
   
   for (const auto &lf : database_) {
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
     return;
   }
   
   ::buildEigenspace(training_images, eigenspace_, NUM_EIGENVALUES);
   saveEigenspace(eigenspace_, eigenspace_prefix_);
   eigenspace_built_ = true;
   
   showInfoDialog("Eigenspace Built", "Eigenspace created successfully!");
   std::cout << "Eigenspace built successfully!" << std::endl;
 }
 
 void ApplicationController::visualizeEmbeddings() {
   if (embedding_database_.empty()) {
     int count = loadEmbeddingDatabase(embedding_database_, embedding_db_path_);
     if (count <= 0) {
       showErrorDialog("Visualization Error",
                      "No embeddings found!",
                      "Train eigenspace embeddings with 'T' key first.");
       return;
     }
   }
   
   std::cout << "\n========== 2D EMBEDDING VISUALIZATION ==========" << std::endl;
   std::cout << "Projecting " << embedding_database_.size() 
             << " embeddings to 2D space..." << std::endl;
   
   visualizeEmbeddings2D(embedding_database_, "Embedding Space - 2D Projection");
   
   std::cout << "Visualization closed." << std::endl;
   std::cout << "================================================\n" << std::endl;
 }