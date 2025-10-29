/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Application controller for training, classification,
 * and evaluation workflows.
 */

 #ifndef APPLICATION_CONTROLLER_H
 #define APPLICATION_CONTROLLER_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <vector>
 #include "features.h"
 #include "database.h"
 #include "recognition.h"
 #include "evaluation.h"
 #include "eigenspace.h"
 #include "segmentation.h"
 
 std::string getTimestamp();
 
 class ApplicationController {
 public:
   ApplicationController(const std::string &database_path,
                         const std::string &evaluation_path,
                         const std::string &eigenspace_prefix,
                         const std::string &embedding_db_path);
   
   void handleBaselineTraining(cv::Mat &frame, cv::Mat &labels,
                               const std::vector<RegionStats> &region_stats,
                               const std::vector<FeatureVector> &feature_vectors);
   
   void handleEigenspaceTraining(cv::Mat &frame, cv::Mat &labels,
                                 const std::vector<RegionStats> &region_stats);
   
   void toggleBaselineClassification();
   void toggleEigenspaceClassification();
   
   cv::Mat createBaselineView(cv::Mat &frame,
                              const std::vector<RegionStats> &region_stats,
                              const std::vector<FeatureVector> &feature_vectors,
                              float unknown_threshold);
   
   cv::Mat createEigenspaceView(cv::Mat &frame, cv::Mat &labels,
                                const std::vector<RegionStats> &region_stats);
   
   void handleEvaluation();
   void handleDatabaseManagement();
   void handleConfusionMatrixComparison();
   void buildEigenspaceFromDatabase();
   void visualizeEmbeddings();
   
   bool isBaselineActive() const { return classification_mode_; }
   bool isEigenspaceActive() const { return eigenspace_classification_mode_; }
   bool isEigenspaceBuilt() const { return eigenspace_built_; }
   
   int getTrainingSampleCount() const { return database_.size(); }
   int getEmbeddingCount() const { return embedding_database_.size(); }
   
   std::string getLastClassifiedLabel() const { return last_result_.label; }
   double getLastDistance() const { return last_result_.distance; }
   bool hasLastResult() const { return has_last_result_; }
 
 private:
   std::string database_path_;
   std::string evaluation_path_;
   std::string eigenspace_prefix_;
   std::string embedding_db_path_;
   
   bool classification_mode_;
   bool eigenspace_classification_mode_;
   bool eigenspace_built_;
   bool has_last_result_;
   
   std::vector<LabeledFeature> database_;
   std::vector<double> std_devs_;
   std::vector<EvaluationResult> evaluation_results_;
   ClassificationResult last_result_;
   
   EigenspaceData eigenspace_;
   std::vector<EmbeddingFeature> embedding_database_;
   
   void reloadDatabase();
 };
 
 #endif