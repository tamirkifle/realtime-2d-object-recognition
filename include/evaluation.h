/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Evaluation utilities for performance testing and
 * confusion matrix generation.
 */

 #ifndef EVALUATION_H
 #define EVALUATION_H
 
 #include <string>
 #include <vector>
 #include <map>
 #include <opencv2/opencv.hpp>
 
 struct EvaluationResult {
   std::string true_label;
   std::string predicted_label;
   double distance;
   double confidence;
 };
 
 /**
  * Records a single evaluation result
  * @param results Vector to append result to
  * @param true_label Ground truth label
  * @param predicted_label System's predicted label
  * @param distance Scaled Euclidean distance
  * @param confidence Classification confidence
  * @return 0 on success
  */
 int recordEvaluation(std::vector<EvaluationResult> &results,
                      const std::string &true_label,
                      const std::string &predicted_label,
                      double distance, double confidence);
 
 /**
  * Builds confusion matrix from evaluation results
  * @param results Vector of evaluation results
  * @param labels List of object labels in desired order
  * @param confusion_matrix Output 2D matrix (labels.size() × labels.size())
  * @return 0 on success
  */
 int buildConfusionMatrix(const std::vector<EvaluationResult> &results,
                          const std::vector<std::string> &labels,
                          std::vector<std::vector<int>> &confusion_matrix);
 
 /**
  * Prints confusion matrix to console
  * @param confusion_matrix 2D confusion matrix
  * @param labels List of object labels
  * @return 0 on success
  */
 int printConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                          const std::vector<std::string> &labels);
 
 /**
  * Displays confusion matrix in GUI window with color coding
  * @param confusion_matrix 2D confusion matrix
  * @param labels List of object labels
  * @param window_title Title for the GUI window
  * @return 0 on success
  */
 int displayConfusionMatrixGUI(const std::vector<std::vector<int>> &confusion_matrix,
                                const std::vector<std::string> &labels,
                                const std::string &window_title = "Confusion Matrix");
 
 /**
  * Computes accuracy from confusion matrix
  * @param confusion_matrix 2D confusion matrix
  * @return Accuracy (0.0 to 1.0)
  */
 double computeAccuracy(const std::vector<std::vector<int>> &confusion_matrix);
 
 /**
  * Saves evaluation results to CSV file
  * @param results Vector of evaluation results
  * @param filename Output CSV filename
  * @return 0 on success
  */
 int saveEvaluationResults(const std::vector<EvaluationResult> &results,
                           const std::string &filename);
 
 /**
  * Loads evaluation results from CSV file
  * @param filename Input CSV filename
  * @param results Output vector of evaluation results
  * @return Number of results loaded, -1 on error
  */
 int loadEvaluationResults(const std::string &filename,
                           std::vector<EvaluationResult> &results);
 
 /**
  * Prompts user for ground truth label during evaluation (GUI version)
  * @return True label entered by user
  */
 std::string promptForTrueLabelGUI();
 
 /**
  * Prompts user for ground truth label during evaluation (console version)
  * @return True label entered by user
  */
 std::string promptForTrueLabel();
 
 #endif