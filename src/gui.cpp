/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of interactive GUI control panel.
 */

 #include "gui.h"
 #include <sstream>
 #include <iomanip>
 
 ControlPanelGUI::ControlPanelGUI(int width, int height) 
   : width_(width), height_(height) {
   panel_ = cv::Mat(height, width, CV_8UC3, cv::Scalar(40, 40, 40));
 }
 
 void ControlPanelGUI::update(const GUIState &state) {
   current_state_ = state;
   
   panel_ = cv::Mat(height_, width_, CV_8UC3, cv::Scalar(40, 40, 40));
   
   drawHeader();
   drawWorkflowSection();
   drawViewControlsSection();
   drawParametersSection();
   drawStatusSection();
 }
 
 void ControlPanelGUI::draw(cv::Mat &panel) {
   panel_.copyTo(panel);
 }
 
 void ControlPanelGUI::drawHeader() {
   cv::putText(panel_, "OBJECT RECOGNITION", cv::Point(20, 35),
               cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
   cv::putText(panel_, "Control Panel", cv::Point(20, 60),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(180, 180, 180), 1);
   
   cv::line(panel_, cv::Point(10, 70), cv::Point(width_ - 10, 70), 
            cv::Scalar(100, 100, 100), 2);
 }
 
 void ControlPanelGUI::drawWorkflowSection() {
   int y_start = 90;
   drawSectionHeader("WORKFLOW", y_start);
   
   cv::Scalar step_complete(100, 200, 100);
   cv::Scalar step_active(100, 150, 255);
   cv::Scalar step_inactive(100, 100, 100);
   
   std::vector<std::string> steps = {
     "1. Train Baseline (n)",
     "2. Build Eigenspace (b)",
     "3. Train Eigenspace (T)",
     "4. Classify Objects (c/E)"
   };
   
   std::vector<bool> step_status = {
     current_state_.num_training_samples > 0,
     current_state_.eigenspace_built,
     current_state_.num_embeddings > 0,
     current_state_.classification_mode || current_state_.eigenspace_classification_mode
   };
   
   for (size_t i = 0; i < steps.size(); i++) {
     cv::Scalar color = step_status[i] ? step_complete : step_inactive;
     int y = y_start + 30 + i * 25;
     
     cv::circle(panel_, cv::Point(30, y), 6, color, -1);
     cv::putText(panel_, steps[i], cv::Point(45, y + 5),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(220, 220, 220), 1);
   }
 }
 
 void ControlPanelGUI::drawViewControlsSection() {
   int y_start = 240;
   drawSectionHeader("VIEW CONTROLS", y_start);
   
   std::vector<std::pair<std::string, bool>> views = {
     {"Threshold (t)", current_state_.show_threshold},
     {"Cleaned (m)", current_state_.show_cleaned},
     {"Regions (r)", current_state_.show_regions},
     {"Annotated (o)", current_state_.show_annotated},
     {"Features (f)", current_state_.show_features},
     {"Region Info (i)", current_state_.show_region_info}
   };
   
   int x = 20;
   int y = y_start + 30;
   int col_width = 220;
   
   for (size_t i = 0; i < views.size(); i++) {
     int col = i % 2;
     int row = i / 2;
     
     int btn_x = x + col * col_width;
     int btn_y = y + row * 30;
     
     cv::Scalar color = views[i].second ? 
       cv::Scalar(100, 200, 100) : cv::Scalar(80, 80, 80);
     
     cv::rectangle(panel_, cv::Point(btn_x, btn_y), 
                   cv::Point(btn_x + 200, btn_y + 25), color, -1);
     cv::rectangle(panel_, cv::Point(btn_x, btn_y), 
                   cv::Point(btn_x + 200, btn_y + 25), 
                   cv::Scalar(150, 150, 150), 1);
     
     cv::putText(panel_, views[i].first, cv::Point(btn_x + 10, btn_y + 17),
                 cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
   }
 }
 
 void ControlPanelGUI::drawParametersSection() {
   int y_start = 360;
   drawSectionHeader("PARAMETERS", y_start);
   
   int y = y_start + 30;
   
   std::ostringstream threshold_ss;
   if (current_state_.use_dynamic_threshold) {
     threshold_ss << "Dynamic (auto)";
   } else {
     threshold_ss << current_state_.manual_threshold;
   }
   drawParameter("Threshold:", threshold_ss.str(), y);
   y += 25;
   
   std::ostringstream sat_ss;
   sat_ss << (current_state_.use_saturation ? "ON" : "OFF");
   drawParameter("Saturation:", sat_ss.str(), y);
   y += 25;
   
   std::ostringstream morph_ss;
   morph_ss << "C:" << current_state_.morph_close_size 
            << " O:" << current_state_.morph_open_size;
   drawParameter("Morphology:", morph_ss.str(), y);
   y += 25;
   
   std::ostringstream area_ss;
   area_ss << std::fixed << std::setprecision(1) 
           << current_state_.min_area_percent << "%";
   drawParameter("Min Area:", area_ss.str(), y);
   y += 25;
   
   std::ostringstream unk_ss;
   unk_ss << std::fixed << std::setprecision(1) << current_state_.unknown_threshold;
   drawParameter("Unknown Thresh:", unk_ss.str(), y);
 }
 
 void ControlPanelGUI::drawStatusSection() {
   int y_start = 520;
   drawSectionHeader("SYSTEM STATUS", y_start);
   
   int y = y_start + 30;
   
   drawStatusIndicator("Baseline Classifier", current_state_.classification_mode, y);
   y += 25;
   
   drawStatusIndicator("Eigenspace Classifier", 
                      current_state_.eigenspace_classification_mode, y);
   y += 25;
   
   drawStatusIndicator("Eigenspace Built", current_state_.eigenspace_built, y);
   y += 35;
   
   std::ostringstream train_ss;
   train_ss << "Training Samples: " << current_state_.num_training_samples;
   drawParameter("", train_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 25;
   
   std::ostringstream embed_ss;
   embed_ss << "Embeddings: " << current_state_.num_embeddings;
   drawParameter("", embed_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 25;
   
   std::ostringstream region_ss;
   region_ss << "Regions Detected: " << current_state_.num_regions_detected;
   drawParameter("", region_ss.str(), y, cv::Scalar(200, 200, 200));
   y += 35;
   
   if (!current_state_.last_classified_label.empty()) {
     std::ostringstream class_ss;
     class_ss << "Last: " << current_state_.last_classified_label 
              << " (d=" << std::fixed << std::setprecision(2) 
              << current_state_.last_distance << ")";
     drawParameter("", class_ss.str(), y, cv::Scalar(100, 255, 100));
   }
 }
 
 void ControlPanelGUI::drawSectionHeader(const std::string &title, int y) {
   cv::rectangle(panel_, cv::Point(10, y), cv::Point(width_ - 10, y + 25),
                 cv::Scalar(60, 60, 80), -1);
   cv::putText(panel_, title, cv::Point(20, y + 17),
               cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1);
 }
 
 void ControlPanelGUI::drawParameter(const std::string &name, 
                                      const std::string &value, 
                                      int y, cv::Scalar color) {
   std::string full_text = name.empty() ? value : name + " " + value;
   cv::putText(panel_, full_text, cv::Point(30, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
 }
 
 void ControlPanelGUI::drawStatusIndicator(const std::string &label, 
                                           bool active, int y) {
   cv::Scalar color = active ? 
     cv::Scalar(100, 255, 100) : cv::Scalar(100, 100, 100);
   
   cv::circle(panel_, cv::Point(30, y - 3), 6, color, -1);
   cv::circle(panel_, cv::Point(30, y - 3), 7, cv::Scalar(180, 180, 180), 1);
   
   cv::putText(panel_, label, cv::Point(45, y),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(220, 220, 220), 1);
 }
 
 void ControlPanelGUI::handleMouseClick(int x, int y) {
   for (auto &button : buttons_) {
     if (button.rect.contains(cv::Point(x, y))) {
       if (button.callback) {
         button.callback();
       }
       if (button.is_toggle) {
         button.is_active = !button.is_active;
       }
       break;
     }
   }
 }
 
 void ControlPanelGUI::registerCallback(const std::string &button_name, 
                                         std::function<void()> callback) {
   for (auto &button : buttons_) {
     if (button.label == button_name) {
       button.callback = callback;
       break;
     }
   }
 }
 
 ButtonRegion ControlPanelGUI::createButton(int x, int y, int w, int h,
                                             const std::string &label,
                                             bool is_toggle) {
   ButtonRegion btn;
   btn.rect = cv::Rect(x, y, w, h);
   btn.label = label;
   btn.is_toggle = is_toggle;
   btn.is_active = false;
   btn.active_color = cv::Scalar(100, 200, 100);
   btn.inactive_color = cv::Scalar(80, 80, 100);
   return btn;
 }
 
 void ControlPanelGUI::drawButton(const ButtonRegion &button) {
   cv::Scalar color = (button.is_toggle && button.is_active) ? 
     button.active_color : button.inactive_color;
   
   cv::rectangle(panel_, button.rect, color, -1);
   cv::rectangle(panel_, button.rect, cv::Scalar(150, 150, 150), 2);
   
   int text_x = button.rect.x + button.rect.width / 2;
   int text_y = button.rect.y + button.rect.height / 2 + 5;
   
   cv::Size text_size = cv::getTextSize(button.label, cv::FONT_HERSHEY_SIMPLEX, 
                                        0.5, 1, nullptr);
   text_x -= text_size.width / 2;
   
   cv::putText(panel_, button.label, cv::Point(text_x, text_y),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
 }