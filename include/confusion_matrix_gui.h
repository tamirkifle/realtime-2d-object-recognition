/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: GUI components for confusion matrix visualization.
 * Provides visual rendering and side-by-side comparison of classifier
 * performance with color-coded cells, accuracy metrics, and screenshot
 * capability for reporting and analysis.
 */

 #ifndef CONFUSION_MATRIX_GUI_H
 #define CONFUSION_MATRIX_GUI_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <vector>
 #include "evaluation.h"
 
 /**
  * Prompts user for ground truth label via GUI dialog.
  * Used during evaluation to collect true labels for confusion matrix.
  * Provides interactive text input with visual feedback.
  * 
  * @return True label entered by user (empty string if cancelled)
  */
 std::string promptForTrueLabelGUI();
 
 /**
  * Renders single confusion matrix as visual image.
  * Creates color-coded matrix with green diagonal (correct) and red
  * off-diagonal (errors). Includes percentages and accuracy metrics.
  * 
  * @param confusion_matrix 2D confusion matrix (rows=true, cols=predicted)
  * @param labels List of object labels in order
  * @param classifier_name Name to display as title
  * @return OpenCV Mat containing rendered confusion matrix visualization
  */
 cv::Mat renderConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                                const std::vector<std::string> &labels,
                                const std::string &classifier_name);
 
 /**
  * Displays side-by-side confusion matrices for all classifiers.
  * Shows baseline and eigenspace results in single window for easy
  * comparison. Supports screenshot saving with 'S' key.
  * 
  * @param results Vector of evaluation results from testing
  * @param labels List of object labels
  * @param window_title Title for comparison window
  * @return 0 on success, -1 if no results available
  */
 int displayConfusionMatrixComparison(const std::vector<EvaluationResult> &results,
                                      const std::vector<std::string> &labels,
                                      const std::string &window_title = "Confusion Matrix Comparison");
 
 #endif