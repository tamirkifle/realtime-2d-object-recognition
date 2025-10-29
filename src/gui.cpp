/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of unified GUI with embedded video grid.
 */

 #include "gui.h"
 #include <sstream>
 #include <iomanip>
 #include <vector>
 
 UnifiedGUI::UnifiedGUI(int cell_width, int cell_height, int control_panel_width)
   : cell_width_(cell_width), cell_height_(cell_height), 
     control_panel_width_(control_panel_width) {
   
   grid_cols_ = 3;
   grid_rows_ = 3;
   
   total_width_ = grid_cols_ * cell_width_ + control_panel_width_;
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
   output = cv::Mat(total_height_, total_width_, CV_8UC3, cv::Scalar(30, 30, 30));
   
   drawVideoGrid(output);
   drawControlPanel(output);
 }
 
 void UnifiedGUI::drawVideoGrid(cv::Mat &canvas) {
   std::vector<std::string> feed_order = {
     "Original", "Thresholded", "Cleaned",
     "Regions", "Annotated", "Features",
     "Baseline", "Eigenspace", "Empty"
   };
   
   int feed_idx = 0;
   for (int row = 0; row < grid_rows_; row++) {
     for (int col = 0; col < grid_cols_; col++) {
       if (feed_idx < feed_order.size()) {
         std::string feed_name = feed_order[feed_idx];
         auto it = feeds_.find(feed_name);
         
         if (it != feeds_.end() && it->second.enabled && !it->second.frame.empty()) {
           drawFeedCell(canvas, it->second, row, col);
         } else {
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
   
   cv::Mat resized;
   cv::resize(feed.frame, resized, cv::Size(cell_width_ - 4, cell_height_ - 30));
   
   cv::Rect roi(x + 2, y + 28, cell_width_ - 4, cell_height_ - 30);
   
   if (resized.channels() == 1) {
     cv::Mat colored;
     cv::cvtColor(resized, colored, cv::COLOR_GRAY2BGR);
     colored.copyTo(canvas(roi));
   } else {
     resized.copyTo(canvas(roi));
   }
   
   cv::rectangle(canvas, cv::Point(x, y), 
                cv::Point(x + cell_width_, y + cell_height_),
                cv::Scalar(100, 100, 100), 2);
   
   cv::rectangle(canvas, cv::Point(x, y), cv::Point(x + cell_width_, y + 26),
                cv::Scalar(60, 60, 80), -1);
   
   cv::putText(canvas, feed.name, cv::Point(x + 8, y + 18),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
 }
 
 void UnifiedGUI::drawControlPanel(cv::Mat &canvas) {
   int panel_x = grid_cols_ * cell_width_;
   cv::Rect panel_roi(panel_x, 0, control_panel_width_, total_height_);
   cv::Mat panel = canvas(panel_roi);
   panel.setTo(cv::Scalar(40, 40, 40));
   
   int y = 40;
   
   cv::putText(panel, "CONTROL PANEL", cv::Point(20, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
   y += 30;
   
   cv::line(panel, cv::Point(10, y), cv::Point(control_panel_width_ - 10, y),
            cv::Scalar(100, 100, 100), 1);
   y += 20;
   
   drawWorkflowSection(panel, y);
   y += 20;
   drawParametersSection(panel, y);
   y += 20;
   drawStatusSection(panel, y);
 }
 
 void UnifiedGUI::drawWorkflowSection(cv::Mat &panel, int &y) {
   drawSectionHeader(panel, "WORKFLOW", y);
   y += 40;
   
   cv::Scalar step_complete(100, 200, 100);
   cv::Scalar step_inactive(80, 80, 80);
   
   std::vector<std::pair<std::string, bool>> steps = {
     {"1. Train Baseline (n)", current_state_.num_training_samples > 0},
     {"2. Build Eigenspace (b)", current_state_.eigenspace_built},
     {"3. Train Eigenspace (T)", current_state_.num_embeddings > 0},
     {"4. Classify (c/E)", current_state_.classification_mode || 
                           current_state_.eigenspace_classification_mode}
   };
   
   for (const auto &step : steps) {
     cv::Scalar color = step.second ? step_complete : step_inactive;
     cv::circle(panel, cv::Point(25, y), 5, color, -1);
     cv::circle(panel, cv::Point(25, y), 6, cv::Scalar(150, 150, 150), 1);
     
     cv::putText(panel, step.first, cv::Point(38, y + 4),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(220, 220, 220), 1);
     y += 22;
   }
   
   y += 10;
 }
 
 void UnifiedGUI::drawParametersSection(cv::Mat &panel, int &y) {
   drawSectionHeader(panel, "PARAMETERS", y);
   y += 40;
   
   std::ostringstream threshold_ss;
   if (current_state_.use_dynamic_threshold) {
     threshold_ss << "Dynamic";
   } else {
     threshold_ss << current_state_.manual_threshold;
   }
   drawParameter(panel, "Threshold:", threshold_ss.str(), y);
   y += 20;
   
   std::ostringstream sat_ss;
   sat_ss << (current_state_.use_saturation ? "ON" : "OFF");
   drawParameter(panel, "Saturation:", sat_ss.str(), y);
   y += 20;
   
   std::ostringstream morph_ss;
   morph_ss << "C:" << current_state_.morph_close_size 
            << " O:" << current_state_.morph_open_size;
   drawParameter(panel, "Morphology:", morph_ss.str(), y);
   y += 20;
   
   std::ostringstream area_ss;
   area_ss << std::fixed << std::setprecision(1) 
           << current_state_.min_area_percent << "%";
   drawParameter(panel, "Min Area:", area_ss.str(), y);
   y += 20;
   
   std::ostringstream unk_ss;
   unk_ss << std::fixed << std::setprecision(1) << current_state_.unknown_threshold;
   drawParameter(panel, "Unk Thresh:", unk_ss.str(), y);
   y += 20;
   
   y += 10;
 }
 
 void UnifiedGUI::drawStatusSection(cv::Mat &panel, int &y) {
   drawSectionHeader(panel, "STATUS", y);
   y += 40;
   
   drawStatusIndicator(panel, "Baseline", current_state_.classification_mode, y);
   y += 20;
   
   drawStatusIndicator(panel, "Eigenspace", 
                      current_state_.eigenspace_classification_mode, y);
   y += 20;
   
   drawStatusIndicator(panel, "Eigen Built", current_state_.eigenspace_built, y);
   y += 30;
   
   std::ostringstream train_ss;
   train_ss << "Samples: " << current_state_.num_training_samples;
   drawParameter(panel, "", train_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 20;
   
   std::ostringstream embed_ss;
   embed_ss << "Embeddings: " << current_state_.num_embeddings;
   drawParameter(panel, "", embed_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 20;
   
   std::ostringstream region_ss;
   region_ss << "Regions: " << current_state_.num_regions_detected;
   drawParameter(panel, "", region_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 30;
   
   if (!current_state_.last_classified_label.empty()) {
     std::ostringstream class_ss;
     class_ss << "Last: " << current_state_.last_classified_label 
              << " (" << std::fixed << std::setprecision(2) 
              << current_state_.last_distance << ")";
     drawParameter(panel, "", class_ss.str(), y, cv::Scalar(100, 255, 100));
     y += 20;
   }
 }
 
 void UnifiedGUI::drawSectionHeader(cv::Mat &panel, const std::string &title, int y) {
   cv::rectangle(panel, cv::Point(5, y), cv::Point(control_panel_width_ - 5, y + 20),
                 cv::Scalar(60, 60, 80), -1);
   cv::putText(panel, title, cv::Point(12, y + 14),
               cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
 }
 
 void UnifiedGUI::drawParameter(cv::Mat &panel, const std::string &name, 
                                 const std::string &value, int y, cv::Scalar color) {
   std::string full_text = name.empty() ? value : name + " " + value;
   cv::putText(panel, full_text, cv::Point(15, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
 }
 
 void UnifiedGUI::drawStatusIndicator(cv::Mat &panel, const std::string &label, 
                                      bool active, int y) {
   cv::Scalar color = active ? 
     cv::Scalar(100, 255, 100) : cv::Scalar(80, 80, 80);
   
   cv::circle(panel, cv::Point(20, y - 2), 5, color, -1);
   cv::circle(panel, cv::Point(20, y - 2), 6, cv::Scalar(150, 150, 150), 1);
   
   cv::putText(panel, label, cv::Point(32, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(220, 220, 220), 1);
 }