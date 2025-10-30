/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of unified GUI with embedded video grid.
 * Renders 3x3 video grid with two-column control panel in single window.
 * Provides professional interface showing all processing stages and controls
 * simultaneously for comprehensive system monitoring.
 */

 #include "gui.h"
 #include <sstream>
 #include <iomanip>
 #include <vector>
 
 UnifiedGUI::UnifiedGUI(int cell_width, int cell_height, int right_panel_width)
   : cell_width_(cell_width), cell_height_(cell_height), 
     right_panel_width_(right_panel_width) {
   
   // Define grid dimensions
   grid_cols_ = 3;
   grid_rows_ = 3;
   
   // Calculate total window dimensions
   total_width_ = grid_cols_ * cell_width_ + right_panel_width;
   total_height_ = grid_rows_ * cell_height_;
 }
 
 void UnifiedGUI::setFeed(const std::string &name, const cv::Mat &frame, bool enabled) {
   VideoFeed feed;
   feed.name = name;
   feed.frame = frame.clone();
   feed.enabled = enabled;
   feeds_[name] = feed;
 }
 
 void UnifiedGUI::updateState(const GUIState &state) {
   current_state_ = state;
 }
 
 void UnifiedGUI::render(cv::Mat &output) {
   // Create canvas with dark background
   output = cv::Mat(total_height_, total_width_, CV_8UC3, cv::Scalar(30, 30, 30));
   
   // Draw left side: 3x3 video grid
   drawVideoGrid(output);
   
   // Draw right side: control panel
   drawRightPanel(output);
 }
 
 void UnifiedGUI::drawVideoGrid(cv::Mat &canvas) {
   // Define fixed feed order for grid cells
   std::vector<std::string> feed_order = {
     "Original", "Thresholded", "Cleaned",
     "Regions", "Annotated", "Features",
     "Baseline", "Eigenspace", "Empty"
   };
   
   int feed_idx = 0;
   
   // Draw each grid cell
   for (int row = 0; row < grid_rows_; row++) {
     for (int col = 0; col < grid_cols_; col++) {
       if (feed_idx < feed_order.size()) {
         std::string feed_name = feed_order[feed_idx];
         auto it = feeds_.find(feed_name);
         
         // Draw feed if available and enabled
         if (it != feeds_.end() && it->second.enabled && !it->second.frame.empty()) {
           drawFeedCell(canvas, it->second, row, col);
         } else {
           // Draw disabled/empty cell
           int x = col * cell_width_;
           int y = row * cell_height_;
           cv::rectangle(canvas, cv::Point(x, y), 
                        cv::Point(x + cell_width_, y + cell_height_),
                        cv::Scalar(50, 50, 50), -1);
           cv::rectangle(canvas, cv::Point(x, y), 
                        cv::Point(x + cell_width_, y + cell_height_),
                        cv::Scalar(80, 80, 80), 2);
           
           std::string label = (feed_name == "Empty") ? "" : feed_name + " (disabled)";
           if (!label.empty()) {
             cv::putText(canvas, label, 
                        cv::Point(x + 10, y + cell_height_ / 2),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, 
                        cv::Scalar(100, 100, 100), 1);
           }
         }
       }
       feed_idx++;
     }
   }
 }
 
 void UnifiedGUI::drawFeedCell(cv::Mat &canvas, const VideoFeed &feed, 
                                int row, int col) {
   int x = col * cell_width_;
   int y = row * cell_height_;
   
   // Resize frame to fit cell (minus title bar)
   cv::Mat resized;
   cv::resize(feed.frame, resized, cv::Size(cell_width_ - 4, cell_height_ - 30));
   
   // Copy frame into cell
   cv::Rect roi(x + 2, y + 28, cell_width_ - 4, cell_height_ - 30);
   
   if (resized.channels() == 1) {
     cv::Mat colored;
     cv::cvtColor(resized, colored, cv::COLOR_GRAY2BGR);
     colored.copyTo(canvas(roi));
   } else {
     resized.copyTo(canvas(roi));
   }
   
   // Draw cell border
   cv::rectangle(canvas, cv::Point(x, y), 
                cv::Point(x + cell_width_, y + cell_height_),
                cv::Scalar(100, 100, 100), 2);
   
   // Draw title bar
   cv::rectangle(canvas, cv::Point(x, y), cv::Point(x + cell_width_, y + 26),
                cv::Scalar(60, 60, 80), -1);
   
   cv::putText(canvas, feed.name, cv::Point(x + 8, y + 18),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
 }
 
 void UnifiedGUI::drawRightPanel(cv::Mat &canvas) {
   int panel_x = grid_cols_ * cell_width_;
   cv::Rect panel_roi(panel_x, 0, right_panel_width_, total_height_);
   cv::Mat panel = canvas(panel_roi);
   panel.setTo(cv::Scalar(40, 40, 40));
   
   // Split panel into two columns
   int left_col_width = right_panel_width_ / 2;
   int right_col_width = right_panel_width_ / 2;
   
   cv::Mat left_col = panel(cv::Rect(0, 0, left_col_width, total_height_));
   cv::Mat right_col = panel(cv::Rect(left_col_width, 0, right_col_width, total_height_));
   
   // Draw vertical divider between columns
   cv::line(panel, cv::Point(left_col_width, 0), 
            cv::Point(left_col_width, total_height_),
            cv::Scalar(80, 80, 80), 2);
   
   // Render left column: controls
   int y_left = 20;
   drawControlsSection(left_col, y_left);
   
   // Render right column: workflow, parameters, status
   int y_right = 20;
   drawWorkflowSection(right_col, y_right);
   drawParametersSection(right_col, y_right);
   drawStatusSection(right_col, y_right);
 }
 
 void UnifiedGUI::drawControlsSection(cv::Mat &panel, int &y) {
   int col_width = panel.cols;
   
   // Draw section header
   cv::rectangle(panel, cv::Point(5, y), cv::Point(col_width - 5, y + 20),
                 cv::Scalar(60, 60, 80), -1);
   cv::putText(panel, "CONTROLS", cv::Point(12, y + 14),
               cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
   y += 40;
   
   // Training & classification controls
   drawControlItem(panel, "n", "Train baseline", y); y += 18;
   drawControlItem(panel, "c", "Baseline classify", y); y += 18;
   drawControlItem(panel, "b", "Build eigenspace", y); y += 18;
   drawControlItem(panel, "T", "Train eigenspace", y); y += 18;
   drawControlItem(panel, "E", "Eigen classify", y); y += 22;
   
   // View toggle controls
   drawControlItem(panel, "t", "Toggle threshold", y); y += 18;
   drawControlItem(panel, "m", "Toggle cleaned", y); y += 18;
   drawControlItem(panel, "r", "Toggle regions", y); y += 18;
   drawControlItem(panel, "o", "Toggle annotated", y); y += 18;
   drawControlItem(panel, "f", "Toggle features", y); y += 22;
   
   // Utility controls
   drawControlItem(panel, "s", "Save frames", y); y += 18;
   drawControlItem(panel, "e", "Record eval", y); y += 18;
   drawControlItem(panel, "x", "Compare matrix", y); y += 18;
   drawControlItem(panel, "v", "Manage database", y); y += 18;
   drawControlItem(panel, "p", "Print features", y); y += 18;
   drawControlItem(panel, "l", "Load image", y); y += 18;
   drawControlItem(panel, "w", "Embed debug", y); y += 22;
   
   // Parameter adjustment controls
   drawControlItem(panel, "+/-", "Threshold", y); y += 18;
   drawControlItem(panel, "d", "Dynamic thresh", y); y += 18;
   drawControlItem(panel, "a", "Saturation", y); y += 18;
   drawControlItem(panel, "[/]", "Close size", y); y += 18;
   drawControlItem(panel, "{/}", "Open size", y); y += 18;
   drawControlItem(panel, "</>", "Min area %", y); y += 18;
   drawControlItem(panel, "u/U", "Unk threshold", y); y += 22;
   drawControlItem(panel, "i/I", "Eig unk thr", y); y += 22;
   drawControlItem(panel, "y/Y", "Softmax temp", y); y += 22;


   
   drawControlItem(panel, "q", "Quit", y); y += 18;
   
   y += 10;
 }
 
 void UnifiedGUI::drawControlItem(cv::Mat &panel, const std::string &key,
                                   const std::string &description, int y) {
   // Draw key in highlight color
   cv::putText(panel, key, cv::Point(12, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(100, 200, 255), 1);
   
   // Draw description in standard color
   cv::putText(panel, description, cv::Point(55, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(200, 200, 200), 1);
 }
 
 void UnifiedGUI::drawWorkflowSection(cv::Mat &panel, int &y) {
   int col_width = panel.cols;
   
   // Draw section header
   cv::rectangle(panel, cv::Point(5, y), cv::Point(col_width - 5, y + 20),
                 cv::Scalar(60, 60, 80), -1);
   cv::putText(panel, "WORKFLOW", cv::Point(12, y + 14),
               cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
   y += 40;
   
   // Define workflow steps with completion criteria
   cv::Scalar step_complete(100, 200, 100);
   cv::Scalar step_inactive(80, 80, 80);
   
   std::vector<std::pair<std::string, bool>> steps = {
     {"1. Train Base", current_state_.num_training_samples > 0},
     {"2. Build Eigen", current_state_.eigenspace_built},
     {"3. Train Eigen", current_state_.num_embeddings > 0},
     {"4. Classify", current_state_.classification_mode || 
                     current_state_.eigenspace_classification_mode}
   };
   
   // Draw each workflow step with status indicator
   for (const auto &step : steps) {
     cv::Scalar color = step.second ? step_complete : step_inactive;
     cv::circle(panel, cv::Point(20, y), 5, color, -1);
     cv::circle(panel, cv::Point(20, y), 6, cv::Scalar(150, 150, 150), 1);
     
     cv::putText(panel, step.first, cv::Point(32, y + 4),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(220, 220, 220), 1);
     y += 22;
   }
   
   y += 10;
 }
 
 void UnifiedGUI::drawParametersSection(cv::Mat &panel, int &y) {
   int col_width = panel.cols;
   
   // Draw section header
   cv::rectangle(panel, cv::Point(5, y), cv::Point(col_width - 5, y + 20),
                 cv::Scalar(60, 60, 80), -1);
   cv::putText(panel, "PARAMETERS", cv::Point(12, y + 14),
               cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
   y += 40;
   
   // Display threshold setting
   std::ostringstream threshold_ss;
   if (current_state_.use_dynamic_threshold) {
     threshold_ss << "Dynamic";
   } else {
     threshold_ss << current_state_.manual_threshold;
   }
   drawParameter(panel, "Thresh:", threshold_ss.str(), y);
   y += 18;
   
   // Display saturation enhancement status
   std::ostringstream sat_ss;
   sat_ss << (current_state_.use_saturation ? "ON" : "OFF");
   drawParameter(panel, "Saturation:", sat_ss.str(), y);
   y += 18;
   
   // Display morphology kernel sizes
   std::ostringstream morph_ss;
   morph_ss << "C:" << current_state_.morph_close_size 
            << " O:" << current_state_.morph_open_size;
   drawParameter(panel, "Morph:", morph_ss.str(), y);
   y += 18;
   
   // Display minimum area threshold
   std::ostringstream area_ss;
   area_ss << std::fixed << std::setprecision(1) 
           << current_state_.min_area_percent << "%";
   drawParameter(panel, "Min Area:", area_ss.str(), y);
   y += 18;

   // Display baseline unknown threshold
   std::ostringstream unk_ss;
   unk_ss << std::fixed << std::setprecision(1)
          << current_state_.unknown_threshold;
   drawParameter(panel, "Base Unk:", unk_ss.str(), y);
   y += 18;

   // Display eigenspace unknown threshold
   std::ostringstream eunk_ss;
   eunk_ss << std::fixed << std::setprecision(2)
           << current_state_.eigenspace_unknown_threshold;
   drawParameter(panel, "Eig Unk:", eunk_ss.str(), y);
   y += 18;

   // Display softmax temperature
   std::ostringstream temp_ss;
   temp_ss << std::fixed << std::setprecision(0)
           << current_state_.softmax_temperature;
   drawParameter(panel, "Softmax T:", temp_ss.str(), y);
   y += 18;

   y += 10;
 }
 
 void UnifiedGUI::drawStatusSection(cv::Mat &panel, int &y) {
   int col_width = panel.cols;
   
   // Draw section header
   cv::rectangle(panel, cv::Point(5, y), cv::Point(col_width - 5, y + 20),
                 cv::Scalar(60, 60, 80), -1);
   cv::putText(panel, "STATUS", cv::Point(12, y + 14),
               cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
   y += 40;
   
   // Draw classifier status indicators
   drawStatusIndicator(panel, "Baseline", current_state_.classification_mode, y);
   y += 18;
   
   drawStatusIndicator(panel, "Eigenspace", 
                      current_state_.eigenspace_classification_mode, y);
   y += 18;
   
   drawStatusIndicator(panel, "Built", current_state_.eigenspace_built, y);
   y += 40;
   
   // Draw training statistics
   std::ostringstream train_ss;
   train_ss << "Samples: " << current_state_.num_training_samples;
   drawParameter(panel, "", train_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 18;
   
   std::ostringstream embed_ss;
   embed_ss << "Embeds: " << current_state_.num_embeddings;
   drawParameter(panel, "", embed_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 18;
   
   std::ostringstream region_ss;
   region_ss << "Regions: " << current_state_.num_regions_detected;
   drawParameter(panel, "", region_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 40;
   
   // Draw last classification result if available
   if (!current_state_.last_classified_label.empty()) {
     std::ostringstream class_ss;
     class_ss << current_state_.last_classified_label 
              << " (d=" << std::fixed << std::setprecision(2) 
              << current_state_.last_distance << ")";
     drawParameter(panel, "Last:", class_ss.str(), y, cv::Scalar(100, 255, 100));
     y += 18;
   }
 }
 
 void UnifiedGUI::drawParameter(cv::Mat &panel, const std::string &name, 
                                 const std::string &value, int y, cv::Scalar color) {
   std::string full_text = name.empty() ? value : name + " " + value;
   cv::putText(panel, full_text, cv::Point(12, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.38, color, 1);
 }
 
 void UnifiedGUI::drawStatusIndicator(cv::Mat &panel, const std::string &label, 
                                      bool active, int y) {
   // Choose color based on active state
   cv::Scalar color = active ? 
     cv::Scalar(100, 255, 100) : cv::Scalar(80, 80, 80);
   
   // Draw status circle
   cv::circle(panel, cv::Point(17, y - 2), 5, color, -1);
   cv::circle(panel, cv::Point(17, y - 2), 6, cv::Scalar(150, 150, 150), 1);
   
   // Draw label text
   cv::putText(panel, label, cv::Point(28, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(220, 220, 220), 1);
 }
 
 void showErrorDialog(const std::string &title, 
                      const std::string &message,
                      const std::string &details) {
   int dialog_width = 500;
   int dialog_height = details.empty() ? 200 : 250;
   
   cv::Mat dialog(dialog_height, dialog_width, CV_8UC3, cv::Scalar(50, 50, 50));
   
   // Draw error title
   cv::putText(dialog, title, cv::Point(20, 40),
               cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(100, 100, 255), 2);
   
   // Draw message lines
   int y = 80;
   std::istringstream iss(message);
   std::string line;
   while (std::getline(iss, line)) {
     cv::putText(dialog, line, cv::Point(20, y),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
     y += 25;
   }
   
   // Draw details if provided
   if (!details.empty()) {
     y += 10;
     cv::putText(dialog, details, cv::Point(20, y),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     y += 25;
   }
   
   // Draw OK button
   int button_y = dialog_height - 50;
   cv::rectangle(dialog, cv::Point(dialog_width / 2 - 50, button_y),
                 cv::Point(dialog_width / 2 + 50, button_y + 35),
                 cv::Scalar(80, 80, 100), -1);
   cv::rectangle(dialog, cv::Point(dialog_width / 2 - 50, button_y),
                 cv::Point(dialog_width / 2 + 50, button_y + 35),
                 cv::Scalar(150, 150, 150), 2);
   
   cv::putText(dialog, "OK", cv::Point(dialog_width / 2 - 15, button_y + 23),
               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
   
   // Display dialog and wait
   cv::namedWindow(title, cv::WINDOW_AUTOSIZE);
   cv::imshow(title, dialog);
   cv::waitKey(0);
   cv::destroyWindow(title);
 }
 
 void showInfoDialog(const std::string &title, const std::string &message) {
   int dialog_width = 500;
   int dialog_height = 180;
   
   cv::Mat dialog(dialog_height, dialog_width, CV_8UC3, cv::Scalar(50, 50, 50));
   
   // Draw info title
   cv::putText(dialog, title, cv::Point(20, 40),
               cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(100, 200, 255), 2);
   
   // Draw message lines
   int y = 80;
   std::istringstream iss(message);
   std::string line;
   while (std::getline(iss, line)) {
     cv::putText(dialog, line, cv::Point(20, y),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
     y += 25;
   }
   
   // Draw OK button
   int button_y = dialog_height - 50;
   cv::rectangle(dialog, cv::Point(dialog_width / 2 - 50, button_y),
                 cv::Point(dialog_width / 2 + 50, button_y + 35),
                 cv::Scalar(80, 100, 80), -1);
   cv::rectangle(dialog, cv::Point(dialog_width / 2 - 50, button_y),
                 cv::Point(dialog_width / 2 + 50, button_y + 35),
                 cv::Scalar(150, 150, 150), 2);
   
   cv::putText(dialog, "OK", cv::Point(dialog_width / 2 - 15, button_y + 23),
               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
   
   // Display dialog and wait
   cv::namedWindow(title, cv::WINDOW_AUTOSIZE);
   cv::imshow(title, dialog);
   cv::waitKey(0);
   cv::destroyWindow(title);
 }