/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Evaluation utilities for classifier performance testing.
 * Provides functions for recording classification results, building
 * confusion matrices, computing accuracy metrics, and managing evaluation
 * data persistence. Supports multiple classifier comparison.
 */

 #ifndef EVALUATION_H
 #define EVALUATION_H
 
 #include <string>
 #include <vector>
 #include <map>
 
 /**
  * Enumeration of classifier types for performance tracking.
  */
 enum ClassifierType {
   CLASSIFIER_BASELINE = 0,    // Nearest-neighbor with 7 features
   CLASSIFIER_EIGENSPACE = 1,  // PCA-based eigenspace classifier
   CLASSIFIER_UNKNOWN = 2      // Unknown or invalid classifier
 };
 
 /**
  * Structure containing single classification evaluation result.
  */
 struct EvaluationResult {
   std::string true_label;      // Ground truth label
   std::string predicted_label; // System's prediction
   double distance;             // Distance metric value
   double confidence;           // Classification confidence (0.0-1.0)
   ClassifierType classifier;   // Which classifier made prediction
 };
 
 /**
  * Records single evaluation result.
  * Appends classification outcome to evaluation history for later analysis.
  * 
  * @param results Vector to append result to
  * @param true_label Ground truth label
  * @param predicted_label System's predicted label
  * @param distance Distance to nearest neighbor or embedding
  * @param confidence Classification confidence score
  * @param classifier Which classifier type made prediction
  * @return 0 on success
  */
 int recordEvaluation(std::vector<EvaluationResult> &results,
                      const std::string &true_label,
                      const std::string &predicted_label,
                      double distance, double confidence,
                      ClassifierType classifier = CLASSIFIER_BASELINE);
 
 /**
  * Builds confusion matrix from evaluation results.
  * Creates 2D matrix where rows represent true labels and columns
  * represent predicted labels. Filters by classifier type if specified.
  * 
  * @param results Vector of evaluation results
  * @param labels List of object labels in desired matrix order
  * @param confusion_matrix Output NxN matrix (N = number of labels)
  * @param classifier Filter by classifier type (optional)
  * @return 0 on success
  */
 int buildConfusionMatrix(const std::vector<EvaluationResult> &results,
                          const std::vector<std::string> &labels,
                          std::vector<std::vector<int>> &confusion_matrix,
                          ClassifierType classifier = CLASSIFIER_BASELINE);
 
 /**
  * Prints confusion matrix to console with formatting.
  * Displays matrix with row/column labels and overall accuracy.
  * 
  * @param confusion_matrix 2D confusion matrix
  * @param labels List of object labels
  * @param classifier_name Name to display in header
  * @return 0 on success
  */
 int printConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                          const std::vector<std::string> &labels,
                          const std::string &classifier_name = "");
 
 /**
  * Computes overall classification accuracy from confusion matrix.
  * Accuracy = (sum of diagonal) / (sum of all elements)
  * 
  * @param confusion_matrix 2D confusion matrix
  * @return Accuracy as fraction (0.0 to 1.0)
  */
 double computeAccuracy(const std::vector<std::vector<int>> &confusion_matrix);
 
 /**
  * Saves evaluation results to CSV file.
  * Stores all classification results for later analysis and confusion
  * matrix generation. Format: true_label,predicted_label,distance,confidence,classifier
  * 
  * @param results Vector of evaluation results
  * @param filename Output CSV file path
  * @return 0 on success, -1 on file error
  */
 int saveEvaluationResults(const std::vector<EvaluationResult> &results,
                           const std::string &filename);
 
 /**
  * Loads evaluation results from CSV file.
  * Reads previously saved classification results for analysis.
  * 
  * @param filename Input CSV file path
  * @param results Output vector of evaluation results
  * @return Number of results loaded, -1 on error
  */
 int loadEvaluationResults(const std::string &filename,
                           std::vector<EvaluationResult> &results);
 
 /**
  * Converts classifier type enum to string representation.
  * 
  * @param classifier Classifier type enum value
  * @return String name ("baseline", "eigenspace", or "unknown")
  */
 std::string classifierTypeToString(ClassifierType classifier);
 
 /**
  * Parses string to classifier type enum.
  * 
  * @param str String representation
  * @return Classifier type enum value
  */
 ClassifierType stringToClassifierType(const std::string &str);
 
 #endif