import { BrowserRouter,Routes, Route } from "react-router";
import Home from "./Screens/HomeScreen";
import About from "./Screens/AboutScreen";


function App() {
  
  return (
     <BrowserRouter>

     <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/about" element={<About />} />
      </Routes>

     </BrowserRouter>

      
    
  )
}

export default App
