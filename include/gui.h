/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Unified GUI with embedded video feeds in grid layout.
 * Single window containing all video streams (3x3 grid) and control panel
 * (two columns). Provides professional interface for real-time object
 * recognition with all controls and status visible simultaneously.
 */

 #ifndef GUI_H
 #define GUI_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <map>
 
 /**
  * Structure containing current GUI display state.
  * Tracks which views are active and current parameter values.
  */
 struct GUIState {
   bool show_threshold;                  // Threshold view toggle
   bool show_cleaned;                    // Cleaned morphology view toggle
   bool show_regions;                    // Regions view toggle
   bool show_annotated;                  // Annotated view toggle
   bool show_features;                   // Features view toggle
   bool show_baseline;                   // Baseline classification view toggle
   bool show_eigenspace;                 // Eigenspace classification view toggle
   bool classification_mode;             // Baseline classifier active
   bool eigenspace_classification_mode;  // Eigenspace classifier active
   bool use_saturation;                  // Saturation enhancement enabled
   bool use_dynamic_threshold;           // Dynamic threshold enabled
   int manual_threshold;                 // Manual threshold value
   int morph_close_size;                 // Closing kernel size
   int morph_open_size;                  // Opening kernel size
   float min_area_percent;               // Minimum region area percentage
   float unknown_threshold;              // Unknown object threshold
   float eigenspace_unknown_threshold;   // Eigenspace unknown threshold (confidence)
   double softmax_temperature;           // Eigenspace softmax temperature
   int num_training_samples;             // Count of baseline samples
   int num_embeddings;                   // Count of eigenspace embeddings
   bool eigenspace_built;                // Eigenspace PCA basis exists
   int num_regions_detected;             // Current frame region count
   std::string last_classified_label;    // Most recent classification result
   double last_distance;                 // Most recent classification distance
   bool show_embed_debug;                // Eigenspace Embedding Debug view toggle
 };
 
 /**
  * Structure representing a single video feed in the grid.
  */
 struct VideoFeed {
   std::string name;    // Feed display name
   cv::Mat frame;       // Current frame data
   bool enabled;        // Whether feed is currently active
 };
 
 /**
  * Main unified GUI class managing grid and control panel.
  * Handles layout, rendering, and state display for entire interface.
  */
 class UnifiedGUI {
 public:
   /**
    * Constructor initializing GUI dimensions.
    * 
    * @param cell_width Width of each grid cell in pixels
    * @param cell_height Height of each grid cell in pixels
    * @param control_panel_width Width of right control panel in pixels
    */
   UnifiedGUI(int cell_width = 320, int cell_height = 240, 
              int control_panel_width = 400);
   
   /**
    * Sets frame data for a specific video feed.
    * Updates the frame displayed in the named grid cell.
    * 
    * @param name Feed identifier (e.g., "Original", "Baseline")
    * @param frame Frame image data
    * @param enabled Whether feed should be displayed or grayed out
    */
   void setFeed(const std::string &name, const cv::Mat &frame, bool enabled = true);
   
   /**
    * Updates GUI state parameters.
    * Refreshes control panel to reflect current system state.
    * 
    * @param state Current GUI state structure
    */
   void updateState(const GUIState &state);
   
   /**
    * Renders complete GUI to output image.
    * Combines grid layout and control panel into single display.
    * 
    * @param output Output image containing complete GUI (1560x720)
    */
   void render(cv::Mat &output);
   
   /**
    * Gets total GUI width in pixels.
    * @return Total width (grid + control panel)
    */
   int getWidth() const { return total_width_; }
   
   /**
    * Gets total GUI height in pixels.
    * @return Total height
    */
   int getHeight() const { return total_height_; }
 
 private:
   int cell_width_;           // Width of each grid cell
   int cell_height_;          // Height of each grid cell
   int right_panel_width_;    // Width of control panel
   int total_width_;          // Total GUI width
   int total_height_;         // Total GUI height
   int grid_cols_;            // Number of grid columns
   int grid_rows_;            // Number of grid rows
   
   std::map<std::string, VideoFeed> feeds_;  // Feed data storage
   GUIState current_state_;                  // Current state
   
   /**
    * Draws 3x3 video grid on left side of canvas.
    * @param canvas Output canvas to draw on
    */
   void drawVideoGrid(cv::Mat &canvas);
   
   /**
    * Draws control panel on right side of canvas.
    * @param canvas Output canvas to draw on
    */
   void drawRightPanel(cv::Mat &canvas);
   
   /**
    * Draws single video feed cell in grid.
    * @param canvas Output canvas
    * @param feed Feed data to draw
    * @param row Grid row position
    * @param col Grid column position
    */
   void drawFeedCell(cv::Mat &canvas, const VideoFeed &feed, int row, int col);
   
   /**
    * Draws controls section in left column of panel.
    * @param panel Panel canvas
    * @param y Current y position (modified by function)
    */
   void drawControlsSection(cv::Mat &panel, int &y);
   
   /**
    * Draws workflow progress section in right column.
    * @param panel Panel canvas
    * @param y Current y position (modified by function)
    */
   void drawWorkflowSection(cv::Mat &panel, int &y);
   
   /**
    * Draws parameters section in right column.
    * @param panel Panel canvas
    * @param y Current y position (modified by function)
    */
   void drawParametersSection(cv::Mat &panel, int &y);
   
   /**
    * Draws status section in right column.
    * @param panel Panel canvas
    * @param y Current y position (modified by function)
    */
   void drawStatusSection(cv::Mat &panel, int &y);
   
   /**
    * Draws single parameter display line.
    * @param panel Panel canvas
    * @param name Parameter name
    * @param value Parameter value
    * @param y Y position for text
    * @param color Text color
    */
   void drawParameter(cv::Mat &panel, const std::string &name, 
                      const std::string &value, int y, 
                      cv::Scalar color = cv::Scalar(255, 255, 255));
   
   /**
    * Draws status indicator with colored circle.
    * @param panel Panel canvas
    * @param label Status label text
    * @param active Whether status is active (green) or inactive (gray)
    * @param y Y position
    */
   void drawStatusIndicator(cv::Mat &panel, const std::string &label, 
                           bool active, int y);
   
   /**
    * Draws single control item in controls list.
    * @param panel Panel canvas
    * @param key Keyboard key
    * @param description Control description
    * @param y Y position
    */
   void drawControlItem(cv::Mat &panel, const std::string &key,
                       const std::string &description, int y);
 };
 
 /**
  * Displays error message in GUI dialog.
  * Shows title, message, and optional details with OK button.
  * 
  * @param title Error dialog title
  * @param message Main error message
  * @param details Additional details (optional)
  */
 void showErrorDialog(const std::string &title, 
                      const std::string &message,
                      const std::string &details = "");
 
 /**
  * Displays info message in GUI dialog.
  * Shows title and message with OK button.
  * 
  * @param title Info dialog title
  * @param message Info message to display
  */
 void showInfoDialog(const std::string &title, const std::string &message);
 
 #endif