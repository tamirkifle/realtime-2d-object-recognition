/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Application controller for training, classification, and evaluation workflows.
 * Coordinates interaction between GUI, database, classifiers, and eigenspace system.
 * Manages both baseline (nearest-neighbor) and eigenspace (PCA) classification modes.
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
 
 /**
  * Generates timestamp string for file naming.
  * Format: YYYYMMDD_HHMMSS
  * 
  * @return Timestamp string
  */
 std::string getTimestamp();
 
 /**
  * Main application controller coordinating all workflows.
  * Manages training, classification, evaluation, and database operations
  * for both baseline and eigenspace recognition systems.
  */
 class ApplicationController {
 public:
   /**
    * Constructor initializing all file paths and loading existing data.
    * 
    * @param database_path Path to baseline feature database CSV
    * @param evaluation_path Path to evaluation results CSV
    * @param eigenspace_prefix Prefix for eigenspace YAML files
    * @param embedding_db_path Path to eigenspace embedding database
    */
   ApplicationController(const std::string &database_path,
                         const std::string &evaluation_path,
                         const std::string &eigenspace_prefix,
                         const std::string &embedding_db_path);
   
   /**
    * Handles baseline training workflow.
    * Prompts user for label via GUI, extracts features, saves to database,
    * and prepares embedding image for eigenspace training.
    * 
    * @param frame Current video frame
    * @param labels Segmentation label map
    * @param region_stats Detected region statistics
    * @param feature_vectors Extracted feature vectors
    */
   void handleBaselineTraining(cv::Mat &frame, cv::Mat &labels,
                               const std::vector<RegionStats> &region_stats,
                               const std::vector<FeatureVector> &feature_vectors);
   
   /**
    * Handles eigenspace training workflow.
    * Prompts user for label via GUI, projects image into eigenspace,
    * and saves embedding to database. Requires eigenspace to be built first.
    * 
    * @param frame Current video frame
    * @param labels Segmentation label map
    * @param region_stats Detected region statistics
    */
   void handleEigenspaceTraining(cv::Mat &frame, cv::Mat &labels,
                                 const std::vector<RegionStats> &region_stats);
   
   /**
    * Toggles baseline classification mode on/off.
    * Loads database and computes standard deviations when enabling.
    */
   void toggleBaselineClassification();
   
   /**
    * Toggles eigenspace classification mode on/off.
    * Loads eigenspace and embedding database when enabling.
    */
   void toggleEigenspaceClassification();
   
   /**
    * Creates baseline classification visualization frame.
    * Classifies all detected regions and overlays predictions with bounding boxes.
    * 
    * @param frame Current video frame
    * @param region_stats Detected region statistics
    * @param feature_vectors Extracted feature vectors
    * @param unknown_threshold Distance threshold for unknown object detection
    * @return Frame with classification overlays
    */
   cv::Mat createBaselineView(cv::Mat &frame,
                              const std::vector<RegionStats> &region_stats,
                              const std::vector<FeatureVector> &feature_vectors,
                              float unknown_threshold);
   
   /**
    * Creates eigenspace classification visualization frame.
    * Projects regions into eigenspace, classifies, and overlays predictions.
    * 
    * @param frame Current video frame
    * @param labels Segmentation label map
    * @param region_stats Detected region statistics
    * @return Frame with eigenspace classification overlays
    */
   cv::Mat createEigenspaceView(cv::Mat &frame, cv::Mat &labels,
                                const std::vector<RegionStats> &region_stats,
                                float unknown_threshold,
                                double softmax_temperature);


   /**
    * Handles evaluation workflow.
    * Prompts user for true label via GUI and records classification result.
    * Saves evaluation data to CSV for confusion matrix generation.
    */
   void handleEvaluation();
   
   /**
    * Opens database management GUI.
    * Provides interface to view, delete, rename, and clear database entries.
    */
   void handleDatabaseManagement();
   
   /**
    * Displays confusion matrix comparison GUI.
    * Shows side-by-side comparison of baseline and eigenspace performance
    * with accuracy metrics and screenshot capability.
    */
   void handleConfusionMatrixComparison();
   
   /**
    * Builds eigenspace from training images in database.
    * Uses PCA to compute principal components from prepared embedding images.
    * Saves eigenspace to YAML file for later use.
    */
   void buildEigenspaceFromDatabase();
   
   /**
    * Visualizes eigenspace embeddings in 2D using PCA projection.
    * Shows distribution of training samples in reduced dimensional space.
    */
   void visualizeEmbeddings();
   
   /**
    * Checks if baseline classification is currently active.
    * @return true if baseline classifier is enabled
    */
   bool isBaselineActive() const { return classification_mode_; }
   
   /**
    * Checks if eigenspace classification is currently active.
    * @return true if eigenspace classifier is enabled
    */
   bool isEigenspaceActive() const { return eigenspace_classification_mode_; }
   
   /**
    * Checks if eigenspace has been built.
    * @return true if eigenspace PCA basis exists
    */
   bool isEigenspaceBuilt() const { return eigenspace_built_; }
   
   /**
    * Gets count of training samples in baseline database.
    * @return Number of samples
    */
   int getTrainingSampleCount() const { return database_.size(); }
   
   /**
    * Gets count of embeddings in eigenspace database.
    * @return Number of embeddings
    */
   int getEmbeddingCount() const { return embedding_database_.size(); }
   
   /**
    * Gets label from last classification result.
    * @return Predicted label string
    */
   std::string getLastClassifiedLabel() const { return last_result_.label; }
   
   /**
    * Gets distance from last classification result.
    * @return Distance to nearest neighbor
    */
   double getLastDistance() const { return last_result_.distance; }
   
   /**
    * Checks if a classification result is available.
    * @return true if classification has been performed
    */
   bool hasLastResult() const { return has_last_result_; }
 
 private:
   std::string database_path_;         // Path to baseline feature database
   std::string evaluation_path_;       // Path to evaluation results
   std::string eigenspace_prefix_;     // Prefix for eigenspace files
   std::string embedding_db_path_;     // Path to embedding database
   
   bool classification_mode_;          // Baseline classification enabled flag
   bool eigenspace_classification_mode_; // Eigenspace classification enabled flag
   bool eigenspace_built_;             // Eigenspace PCA basis exists flag
   bool has_last_result_;              // Classification result available flag
   
   std::vector<LabeledFeature> database_;        // Baseline training database
   std::vector<double> std_devs_;                // Feature standard deviations
   std::vector<EvaluationResult> evaluation_results_; // Evaluation history
   ClassificationResult last_result_;            // Most recent classification
   
   EigenspaceData eigenspace_;                   // PCA eigenspace basis
   std::vector<EmbeddingFeature> embedding_database_; // Eigenspace embeddings
   
   /**
    * Reloads baseline database from disk and recomputes standard deviations.
    * Called after training to update in-memory data structures.
    */
   void reloadDatabase();
 };
 
 #endif