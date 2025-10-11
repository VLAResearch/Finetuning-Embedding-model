const { spawn } = require('child_process');

// Run the backend using the batch file to activate conda env
const pythonProcess = spawn('start-backend.bat', [], {
  stdio: 'inherit',
  shell: true
});

pythonProcess.on('error', (error) => {
  console.error('Failed to start backend:', error);
  console.log('Make sure Python is installed and dependencies are available');
});

pythonProcess.on('close', (code) => {
  console.log(`Backend process exited with code ${code}`);
});